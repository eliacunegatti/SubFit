#!/usr/bin/env python
"""Launcher for SUBFIT experiments."""

from __future__ import annotations

import argparse
import csv
import gc
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

torch.set_float32_matmul_precision("high")
from transformers import AutoTokenizer

from subfit.datasets import get_data
from subfit.distill import subfit
from subfit.evaluation import compute_perplexity, evaluation_downstream
from subfit.mix_calib import build_mixed_calib_dataset
from subfit.utilities import loadModel

ROOT = PROJECT_ROOT
CACHE_ROOT = ROOT / "llm_weights"
DEFAULT_EVAL_SEED = 42
DEFAULT_RESULTS_CSV = "outdir/subfit_smoke_results.csv"


LOGGER = logging.getLogger("run_subfit")
_COLOR_ENABLED = sys.stderr.isatty() and os.getenv("NO_COLOR") is None
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_COLORS = {
    "SUBFIT": "\033[36m",
    "SETUP": "\033[36m",
    "DATA": "\033[36m",
    "MODEL": "\033[37m",
    "TIME": "\033[2m",
    "EVAL": "\033[34m",
    "RESULT": "\033[32m",
    "DONE": "\033[32m",
    "SKIP": "\033[33m",
}
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)


def _paint(text: str, color: str = "", *, bold: bool = False, dim: bool = False) -> str:
    if not _COLOR_ENABLED:
        return text
    prefix = ""
    if bold:
        prefix += _BOLD
    if dim:
        prefix += _DIM
    prefix += color
    return f"{prefix}{text}{_RESET}"


def _tag(label: str) -> str:
    return _paint(f"[{label}]", _COLORS.get(label, ""), bold=label != "TIME")


def _configure_runtime_output() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    try:
        from datasets import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        if hasattr(hf_logging, "disable_progress_bar"):
            hf_logging.disable_progress_bar()
    except Exception:
        pass
    try:
        from huggingface_hub.utils import disable_progress_bars as disable_hf_hub_progress_bars

        disable_hf_hub_progress_bars()
    except Exception:
        pass
    for logger_name in ("datasets", "huggingface_hub", "accelerate", "transformers"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)


def _configure_cache_dir() -> None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_str = str(CACHE_ROOT)
    os.environ["HF_HOME"] = cache_str
    os.environ["HF_HUB_CACHE"] = cache_str
    os.environ["HUGGINGFACE_HUB_CACHE"] = cache_str
    os.environ["HF_DATASETS_CACHE"] = cache_str
    os.environ["HF_MODULES_CACHE"] = str(CACHE_ROOT / "modules")
    os.environ["HF_XET_CACHE"] = str(CACHE_ROOT / "xet")
    os.environ["HF_ASSETS_CACHE"] = str(CACHE_ROOT / "assets")
    os.environ["XDG_CACHE_HOME"] = str(CACHE_ROOT / "xdg")


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def timeit(label: str):
    class _Timer:
        def __enter__(self):
            self.t0 = time.perf_counter()
            return self

        def __exit__(self, *_exc):
            elapsed = time.perf_counter() - self.t0
            LOGGER.info("%s %s: %.2f s", _tag("TIME"), label, elapsed)

    return _Timer()


def _normalize_sparsity_tag(raw) -> str:
    if raw is None:
        return "NA"
    txt = str(raw).strip()
    if not txt:
        return "NA"
    return txt


def _result_exists(results_csv: str, model: str, sparsity: str, pruning_method: str) -> bool:
    csv_path = Path(results_csv)
    if not csv_path.is_file():
        return False
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (
                row.get("model") == model
                and row.get("sparsity") == sparsity
                and row.get("pruning_method") == pruning_method
            ):
                return True
    return False


def _append_result_row(results_csv: str, row: Dict[str, str]) -> None:
    csv_path = Path(results_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    base_fields = [
        "model",
        "sparsity",
        "pruning_method",
        "ppl_lambada_openai",
        "ppl_c4",
        "ppl_wikitext2",
        "downstream_avg",
        "down_hellaswag",
        "down_piqa",
        "down_winogrande",
        "down_mmlu",
        "down_arc_challenge",
        "down_openbookqa",
        "down_gsm8k",
        "down_boolq",
        "down_truthfulqa_mc1",
        "runtime_sec",
    ]
    existing_rows: List[Dict[str, str]] = []
    existing_fields: List[str] = []
    if csv_path.exists():
        with csv_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            existing_rows = list(reader)

    if existing_fields:
        fields = list(existing_fields)
    else:
        fields = list(base_fields)
    for k in base_fields:
        if k not in fields:
            fields.append(k)
    for k in row.keys():
        if k not in fields:
            fields.append(k)

    rewrite_file = bool(existing_fields) and fields != existing_fields
    mode = "w" if (not existing_fields or rewrite_file) else "a"
    with csv_path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if mode == "w":
            writer.writeheader()
            for old in existing_rows:
                writer.writerow({k: old.get(k, "") for k in fields})
        writer.writerow({k: row.get(k, "") for k in fields})


def display_model_stats(model, tag: str) -> None:
    full_params = sum(p.numel() for p in model.parameters())
    main_params = sum(p.numel() for p in model.model.layers.parameters())
    LOGGER.info("%s %s | full=%s | transformer=%s", _tag("MODEL"), tag, f"{full_params:,}", f"{main_params:,}")


def build_calibration_dataset(
    tokenizer,
    seq_len: int,
    calib_total_samples: int,
    is_instruct: bool = False,
    lm_pool_multiplier: float = 8.0,
    lm_pool_min_docs: int = 512,
    instruct_full_seq_windowing: bool = False,
    instruct_window_selection_mode: str = "start",
) -> torch.utils.data.Dataset:
    lm_set = "slimorca" if is_instruct else "slimpajama"
    lm_samples = calib_total_samples
    lm_tokens = lm_samples * seq_len
    LOGGER.info(
        "%s Calibration | source=%s | windows=%d | tokens=%s",
        _tag("DATA"),
        lm_set,
        lm_samples,
        f"{lm_tokens:,}",
    )
    return build_mixed_calib_dataset(
        tokenizer=tokenizer,
        seq_len=seq_len,
        lm_sets=[lm_set],
        tokens_per_lm_set={lm_set: lm_tokens},
        lm_dataset_size_map={},
        lm_pool_multiplier=lm_pool_multiplier,
        lm_pool_min_docs=lm_pool_min_docs,
        slimpajama_sampling="first",
        slimorca_full_seq_windowing=bool(is_instruct and instruct_full_seq_windowing),
        slimorca_window_selection_mode=str(instruct_window_selection_mode or "start"),
    )


def load_eval_datasets(
    tokenizer,
    seq_len: int,
    eval_sets: Optional[List[str]] = None,
    eval_dataset_size_map: Optional[Dict[str, int]] = None,
    eval_num_tokens_map: Optional[Dict[str, int]] = None,
) -> List[torch.utils.data.Dataset]:
    eval_sets = eval_sets or ["wikitext2", "lambada_openai"]
    eval_dataset_size_map = eval_dataset_size_map or {}
    eval_num_tokens_map = eval_num_tokens_map or {}
    LOGGER.info("%s Preparing final datasets | %s", _tag("EVAL"), ", ".join(eval_sets))
    return [
        get_data(
            name,
            num_tokens=eval_num_tokens_map.get(name, 512_000),
            sequence_length=seq_len,
            tokenizer=tokenizer,
            train=False,
            dataset_size=eval_dataset_size_map.get(name),
        )
        for name in eval_sets
    ]


def _is_instruct_like_model_name(model_name: str) -> bool:
    lower = str(model_name or "").lower()
    base = lower.split("/")[-1]
    return ("instruct" in lower) or ("chat" in lower) or base.endswith("-it") or base.endswith("_it")


def prune_once(
    model_name: str,
    pruning_rate: Optional[float],
    model,
    tokenizer,
    calib_dataset,
    device: str,
    cache_dir: str,
    distill_cfg: argparse.Namespace,
    to_skip: bool = False,
    skip_downstream: bool = False,
    target_blocks_override: Optional[int] = None,
):
    display_model_stats(model, "Original model")

    num_blocks = len(model.model.layers)
    if target_blocks_override is not None:
        target_blocks = int(target_blocks_override)
        target_blocks = max(1, min(target_blocks, num_blocks))
        pruning_rate_eff = target_blocks / num_blocks
    else:
        if pruning_rate is None:
            raise ValueError("Either pruning_rate or target_blocks_override must be provided.")
        target_blocks = int(math.ceil(pruning_rate * num_blocks))
        target_blocks = max(1, min(target_blocks, num_blocks))
        pruning_rate_eff = pruning_rate
    LOGGER.info("%s Compression target | %.1f%% | blocks=%d/%d", _tag("SETUP"), pruning_rate_eff * 100, target_blocks, num_blocks)

    with timeit("structured pruning"):
        subfit_impl = subfit
        distill_kwargs = dict(
            window_size=distill_cfg.calib_seq_len,  # Token length of each calibration window.
            seed=distill_cfg.seed,  # Random seed for calibration sampling and layer selection.
            score_pass1_samples=distill_cfg.pass1_score_samples,  # Calibration windows used to score MLP blocks.
            pass1_score_kind=distill_cfg.pass1_score_kind,  # MLP scoring rule: base uses shared_impact_fit, instruct uses cosine.
            window_selection_mode=distill_cfg.window_selection_mode,  # How calibration windows are cropped from each sequence.
            preserve_window_size=bool(distill_cfg.instruct_full_seq_windowing),  # Keep full instruct-formatted windows when enabled.
            pass0_attn_samples=distill_cfg.pass0_attn_samples,  # Calibration windows used to score Attention blocks.
            pass0_attn_score_kind=distill_cfg.pass0_attn_score_kind,  # Attention scoring rule used in the first selection pass.
            target_sparsity=pruning_rate_eff,  # Effective sparsity after rounding to an integer number of blocks.
            attn_repl_rank=distill_cfg.attn_repl_rank,  # Low-rank dimension of the Attention residual bypass.
            attn_repl_ridge=distill_cfg.attn_repl_ridge,  # Ridge regularization for fitting Attention replacements.
            assistant_weight=distill_cfg.assistant_weight,  # Weight for assistant-response tokens in instruct calibration.
            non_assistant_weight=distill_cfg.non_assistant_weight,  # Weight for non-assistant tokens in instruct calibration.
            mlp_repl_rank=distill_cfg.mlp_repl_rank,  # Low-rank dimension of the MLP residual bypass.
            mlp_repl_ridge=distill_cfg.mlp_repl_ridge,  # Ridge regularization for fitting MLP replacements.
        )
        model = subfit_impl(
            model,
            calib_dataset,
            target_blocks,
            device,
            **distill_kwargs,
        )

    return model


def run_subfit(args: argparse.Namespace) -> None:
    _configure_runtime_output()
    LOGGER.info("%s model=%s | device=%s | output=%s", _tag("SUBFIT"), args.model, args.device, args.results_csv)
    eval_seq_len = args.eval_seq_len
    is_instruct = _is_instruct_like_model_name(args.model)
    if args.pass1_score_kind is None:
        args.pass1_score_kind = "cosine" if is_instruct else "shared_impact_fit"
    if args.pass1_score_samples is None:
        args.pass1_score_samples = 256 if is_instruct else 128
    if args.non_assistant_weight is None:
        args.non_assistant_weight = 0.5 if is_instruct else 1.0
    if args.window_selection_mode is None:
        args.window_selection_mode = "random" if is_instruct else "start"
    if args.instruct_full_seq_windowing is None:
        args.instruct_full_seq_windowing = bool(is_instruct)

    set_seed(args.seed)

    with timeit("load tokenizer"):
        tokenizer = AutoTokenizer.from_pretrained(
            args.model,
            trust_remote_code=True,
            use_fast=False,
            token=args.hf_token,
            cache_dir=args.cache_dir,
        )

    with timeit("build calibration dataset"):
        calib_dataset = build_calibration_dataset(
            tokenizer,
            args.calib_seq_len,
            args.calib_total_samples,
            is_instruct=is_instruct,
            lm_pool_multiplier=8.0,
            lm_pool_min_docs=512,
            instruct_full_seq_windowing=bool(getattr(args, "instruct_full_seq_windowing", False)),
            instruct_window_selection_mode=str(getattr(args, "window_selection_mode", "start")),
        )

    with timeit("load evaluation datasets"):
        set_seed(DEFAULT_EVAL_SEED)
        eval_names = ["lambada_openai", "c4", "wikitext2"]
        eval_datasets = load_eval_datasets(
            tokenizer,
            eval_seq_len,
            eval_sets=eval_names,
            eval_dataset_size_map={},
            eval_num_tokens_map={},
        )

    set_seed(args.seed)

    run_specs = []
    if args.sparsity is not None:
        run_specs.append(("rate", float(args.sparsity)))
    run_specs.extend(("blocks", int(x)) for x in (args.mlp_blocks_to_remove or []))
    if not run_specs:
        raise SystemExit("Provide either --sparsity or --mlp-blocks-to-remove.")

    for run_kind, run_value in run_specs:
        if run_kind == "rate":
            sparsity_tag = _normalize_sparsity_tag(run_value)
        else:
            sparsity_tag = _normalize_sparsity_tag(f"blocks_{run_value}")
        if args.sparsity_tag:
            sparsity_tag = _normalize_sparsity_tag(args.sparsity_tag)

        if _result_exists(args.results_csv, args.model, sparsity_tag, "subfit"):
            LOGGER.info(
                "%s Existing result | csv=%s | model=%s | sparsity=%s | method=%s",
                _tag("SKIP"),
                args.results_csv,
                args.model,
                sparsity_tag,
                "subfit",
            )
            sys.exit(0)

        with timeit(f"load model {args.model}"):
            model = loadModel(args.model, args.cache_dir, args.hf_token)
            model.to(args.device)
            skip_downstream = False

        compression_start = time.perf_counter()
        pruning_rate = float(run_value) if run_kind == "rate" else None
        target_blocks = None if run_kind == "rate" else int(run_value)
        model = prune_once(
            model_name=args.model,
            pruning_rate=pruning_rate,
            model=model,
            tokenizer=tokenizer,
            calib_dataset=calib_dataset,
            device=args.device,
            cache_dir=args.cache_dir,
            distill_cfg=args,
            skip_downstream=skip_downstream,
            target_blocks_override=target_blocks,
        )
        runtime_sec = time.perf_counter() - compression_start

        ppl_by_dataset = _run_common_eval(
            model_path=args.model,
            seq_len=eval_seq_len,
            device=args.device,
            cache_dir=args.cache_dir,
            hf_token=args.hf_token,
            skip_downstream=skip_downstream,
            model_obj=model,
            tokenizer_obj=tokenizer,
            eval_datasets_obj=eval_datasets,
            eval_dataset_names_obj=eval_names,
            model_name_for_downstream=args.model,
        )

        _append_result_row(
            args.results_csv,
            {
                "model": args.model,
                "sparsity": sparsity_tag,
                "pruning_method": "subfit",
                "ppl_lambada_openai": ppl_by_dataset.get("lambada_openai", "NA"),
                "ppl_c4": ppl_by_dataset.get("c4", "NA"),
                "ppl_wikitext2": ppl_by_dataset.get("wikitext2", "NA"),
                **{k: v for k, v in ppl_by_dataset.items() if k.startswith("down_") or k == "downstream_avg"},
                "runtime_sec": f"{runtime_sec:.4f}",
            },
        )
        LOGGER.info("%s Saved row -> %s", _tag("RESULT"), args.results_csv)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    LOGGER.info("%s SUBFIT run completed.", _tag("DONE"))


def _run_common_eval(
    model_path: str,
    seq_len: int,
    device: str,
    cache_dir: str,
    hf_token: Optional[str],
    skip_downstream: bool,
    tokenizer_name: Optional[str] = None,
    model_obj=None,
    tokenizer_obj=None,
    eval_datasets_obj=None,
    eval_dataset_names_obj: Optional[List[str]] = None,
    model_name_for_downstream: Optional[str] = None,
) -> Dict[str, str]:
    LOGGER.info("")
    LOGGER.info("%s Final evaluation | model=%s", _tag("EVAL"), model_path)
    model_id = (model_name_for_downstream or model_path or "").lower()
    is_instruct = _is_instruct_like_model_name(model_id)
    if tokenizer_obj is not None:
        tokenizer = tokenizer_obj
    else:
        with timeit("load tokenizer for eval"):
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    use_fast=False,
                    token=hf_token,
                )
            except Exception as exc:
                if tokenizer_name is None:
                    raise
                LOGGER.warning("%s Tokenizer load failed from %s: %s. Falling back to %s", _tag("EVAL"), model_path, exc, tokenizer_name)
                tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_name,
                    trust_remote_code=True,
                    use_fast=False,
                    token=hf_token,
                )

    if eval_datasets_obj is not None:
        eval_datasets = eval_datasets_obj
    else:
        with timeit("load eval datasets"):
            eval_datasets = load_eval_datasets(tokenizer, seq_len)
    if eval_dataset_names_obj is not None:
        eval_names = list(eval_dataset_names_obj)
    else:
        eval_names = [getattr(ds, "name", f"dataset_{i}") for i, ds in enumerate(eval_datasets)]

    if model_obj is not None:
        model = model_obj
        model.to(device)
        model.eval()
    else:
        with timeit("load model for eval"):
            model = loadModel(model_path, cache_dir, hf_token)
            model.to(device)
            model.eval()

    eval_metrics: Dict[str, str] = {}
    if is_instruct:
        LOGGER.info("%s Instruct model -> downstream tasks", _tag("EVAL"))
        if not skip_downstream:
            ds = evaluation_downstream(model, model_name_for_downstream or model_path)
            vals = [float(v) for v in ds.values()]
            if vals:
                eval_metrics["downstream_avg"] = f"{(sum(vals) / len(vals)):.6f}"
            for task, value in ds.items():
                eval_metrics[f"down_{task}"] = f"{float(value):.6f}"
    else:
        LOGGER.info("%s Base model -> perplexity only", _tag("EVAL"))
        for i, ds in enumerate(eval_datasets):
            ppl = compute_perplexity(model, ds)
            ds_name = str(eval_names[i]) if i < len(eval_names) else getattr(ds, "name", f"dataset_{i}")
            LOGGER.info("%s %-15s ppl=%.2f", _tag("EVAL"), ds_name, ppl)
            eval_metrics[str(ds_name)] = f"{float(ppl):.6f}"

    if model_obj is None:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return eval_metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SUBFIT compression and evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fuse = sub.add_parser(
        "subfit",
        help="Run SUBFIT pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_fuse.add_argument("--model", required=True, help="Hugging Face model id.")
    p_fuse.add_argument("--device", default="cuda", help="Torch device used for compression and evaluation.")
    p_fuse.add_argument("--sparsity", type=float, default=None, help="Target sparsity as a fraction, e.g. 0.125.")
    p_fuse.add_argument("--mlp-blocks-to-remove", type=int, nargs="+", default=None, help="Exact number of block-equivalents to remove; used by JSON experiment wrappers.")
    p_fuse.add_argument("--eval-seq-len", type=int, default=2048, help="Sequence length for final perplexity evaluation.")
    p_fuse.add_argument("--calib-seq-len", type=int, default=1024, help="Sequence length for calibration windows.")
    p_fuse.add_argument("--calib-total-samples", type=int, default=8000, help="Number of calibration windows.")
    p_fuse.add_argument("--cache-dir", default="llm_weights/", help="Hugging Face cache directory.")
    p_fuse.add_argument("--results-csv", default=DEFAULT_RESULTS_CSV, help="CSV file where metrics are appended.")
    p_fuse.add_argument("--sparsity-tag", default="", help="Sparsity label written to the CSV; defaults to --sparsity or blocks_N.")
    p_fuse.add_argument("--hf-token", default=os.getenv("HF_TOKEN"), help="Hugging Face token; defaults to HF_TOKEN.")
    p_fuse.add_argument("--attn-repl-rank", type=int, default=256, help="Low-rank dimension for Attention residual bypasses.")
    p_fuse.add_argument("--attn-repl-ridge", type=float, default=1e-4, help="Ridge regularization for Attention replacement fitting.")
    p_fuse.add_argument("--assistant-weight", type=float, default=1.0, help="Token weight for assistant spans in instruct calibration.")
    p_fuse.add_argument("--non-assistant-weight", type=float, default=None, help="Token weight for non-assistant spans; auto-set for base/instruct when omitted.")
    p_fuse.add_argument(
        "--window-selection-mode",
        choices=["start", "random", "assistant", "boundary_random"],
        default=None,
        help="Calibration window selection policy; auto-set for base/instruct when omitted.",
    )
    p_fuse.add_argument("--instruct-full-seq-windowing", action="store_true", default=None, help="Use full-sequence instruct windowing; auto-enabled for instruct models when omitted.")
    p_fuse.add_argument("--mlp-repl-rank", type=int, default=4096, help="Low-rank dimension for MLP residual bypasses.")
    p_fuse.add_argument("--mlp-repl-ridge", type=float, default=3e-4, help="Ridge regularization for MLP replacement fitting.")
    p_fuse.add_argument("--pass0-attn-samples", type=int, default=256, help="Calibration windows used to score Attention submodules.")
    p_fuse.add_argument(
        "--pass0-attn-score-kind",
        choices=["impact"],
        default="impact",
        help="Attention scoring rule.",
    )
    p_fuse.add_argument("--pass1-score-samples", type=int, default=None, help="Calibration windows used to score MLP submodules; auto-set for base/instruct when omitted.")
    p_fuse.add_argument(
        "--pass1-score-kind",
        choices=["cosine", "shared_impact_fit"],
        default=None,
        help="MLP scoring rule; auto-set for base/instruct when omitted.",
    )
    p_fuse.add_argument("--seed", type=int, default=42, help="Random seed.")

    return parser


def main() -> None:
    _configure_cache_dir()
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "subfit":
        run_subfit(args)

if __name__ == "__main__":
    main()
