#!/usr/bin/env python
"""Launcher for external baseline experiments."""

from __future__ import annotations

import argparse
import csv
import gc
import logging
import os
import shutil
import sys
import tempfile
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

import yaml

from subfit.datasets import get_data
from subfit.evaluation import compute_perplexity, evaluation_downstream
from subfit.utilities import loadModel

ROOT = PROJECT_ROOT
CACHE_ROOT = ROOT / "llm_weights"
DEFAULT_EVAL_SEED = 42
DEFAULT_RESULTS_CSV = "outdir/baseline_results.csv"


LOGGER = logging.getLogger("run_baselines")
_COLOR_ENABLED = sys.stderr.isatty() and os.getenv("NO_COLOR") is None
_RESET = "\033[0m"
_BOLD = "\033[1m"
_COLORS = {
    "REPLACEME": "\033[36m",
    "STREAMLINE": "\033[36m",
    "TIME": "\033[2m",
    "DATA": "\033[36m",
    "EVAL": "\033[34m",
    "RESULT": "\033[32m",
    "DONE": "\033[32m",
    "SKIP": "\033[33m",
    "CLEANUP": "\033[32m",
    "WARN": "\033[31m",
}
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
)


def _paint(text: str, color: str = "", *, bold: bool = False) -> str:
    if not _COLOR_ENABLED:
        return text
    prefix = _BOLD if bold else ""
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


def _add_syspath(path: Path) -> None:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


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


def _prepare_aligned_common_eval(
    tokenizer_source: str,
    eval_seq_len: int,
    cache_dir: str,
    hf_token: Optional[str],
    eval_seed: int,
):
    set_seed(eval_seed)
    eval_names = ["lambada_openai", "c4", "wikitext2"]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=True,
        use_fast=False,
        token=hf_token,
        cache_dir=cache_dir,
    )
    eval_datasets = load_eval_datasets(
        tokenizer,
        eval_seq_len,
        eval_sets=eval_names,
        eval_dataset_size_map={},
        eval_num_tokens_map={},
    )
    return tokenizer, eval_datasets, eval_names


def _is_instruct_like_model_name(model_name: str) -> bool:
    lower = str(model_name or "").lower()
    base = lower.split("/")[-1]
    return ("instruct" in lower) or ("chat" in lower) or base.endswith("-it") or base.endswith("_it")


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


def _load_replaceme_config(path: Path) -> Dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def run_replaceme(
    config_path: str,
    model_override: Optional[str],
    layers_to_skip_override: Optional[int],
    config_overrides: Optional[List[str]],
    eval_seq_len: int,
    skip_downstream: bool,
    device: str,
    cache_dir: str,
    hf_token: Optional[str],
    eval_seed: int,
    results_csv: str,
    sparsity_tag: str,
) -> None:
    _add_syspath(ROOT / "baselines" / "ReplaceMe-main")
    from ReplaceMe import ReplaceMe_pipeline  # type: ignore

    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"ReplaceMe config not found: {cfg_path}")

    config = _load_replaceme_config(cfg_path)
    for override in config_overrides or []:
        if "=" not in override:
            raise ValueError(f"Invalid ReplaceMe config override '{override}'. Expected KEY=VALUE.")
        key, raw_value = override.split("=", 1)
        if not key:
            raise ValueError(f"Invalid ReplaceMe config override '{override}'. Empty key.")
        config[key] = yaml.safe_load(raw_value)
        LOGGER.info("%s override | %s=%r", _tag("REPLACEME"), key, config[key])
    if model_override:
        config["model_path"] = model_override
    if layers_to_skip_override is not None:
        config["layers_to_skip"] = int(layers_to_skip_override)
    config["cache_dir"] = cache_dir
    if hf_token:
        config["token"] = hf_token
    config["skip_eval"] = True

    LOGGER.info(
        "%s model=%s | layers=%s | dataset=%s | config=%s | output=%s",
        _tag("REPLACEME"),
        config.get("model_path"),
        config.get("layers_to_skip"),
        config.get("dataset"),
        cfg_path,
        results_csv,
    )
    LOGGER.info(
        "%s method=%s | min_distance_layer=%s | num_A=%s",
        _tag("REPLACEME"),
        config.get("method"),
        config.get("min_distance_layer"),
        config.get("num_A"),
    )
    eval_model_name = str(model_override or config.get("model_path") or "NA")
    sparsity_tag = _normalize_sparsity_tag(sparsity_tag)
    if _result_exists(results_csv, eval_model_name, sparsity_tag, "replaceme"):
        LOGGER.info(
            "%s Existing result | csv=%s | model=%s | sparsity=%s | method=%s",
            _tag("SKIP"),
            results_csv,
            eval_model_name,
            sparsity_tag,
            "replaceme",
        )
        sys.exit(0)

    compression_start = time.perf_counter()
    pruned_path = ReplaceMe_pipeline.ReplaceMe_pipeline(config)
    runtime_sec = time.perf_counter() - compression_start

    tok_src = model_override or config.get("model_path")
    tokenizer_for_eval, eval_datasets, eval_names = _prepare_aligned_common_eval(
        tokenizer_source=tok_src,
        eval_seq_len=eval_seq_len,
        cache_dir=cache_dir,
        hf_token=hf_token,
        eval_seed=eval_seed,
    )
    ppl_by_dataset = _run_common_eval(
        model_path=pruned_path,
        seq_len=eval_seq_len,
        device=device,
        cache_dir=cache_dir,
        hf_token=hf_token,
        skip_downstream=skip_downstream,
        tokenizer_name=model_override,
        tokenizer_obj=tokenizer_for_eval,
        eval_datasets_obj=eval_datasets,
        eval_dataset_names_obj=eval_names,
        model_name_for_downstream=eval_model_name,
    )
    _append_result_row(
        results_csv,
        {
            "model": eval_model_name,
            "sparsity": sparsity_tag,
            "pruning_method": "replaceme",
            "ppl_lambada_openai": ppl_by_dataset.get("lambada_openai", "NA"),
            "ppl_c4": ppl_by_dataset.get("c4", "NA"),
            "ppl_wikitext2": ppl_by_dataset.get("wikitext2", "NA"),
            **{k: v for k, v in ppl_by_dataset.items() if k.startswith("down_") or k == "downstream_avg"},
            "runtime_sec": f"{runtime_sec:.4f}",
        },
    )
    LOGGER.info("%s Saved row -> %s", _tag("RESULT"), results_csv)
    shutil.rmtree(pruned_path, ignore_errors=True)
    LOGGER.info("%s replaceme run completed.", _tag("DONE"))


def run_streamline(
    mode: str,
    argv: List[str],
    eval_seq_len: int,
    skip_downstream: bool,
    device: str,
    cache_dir: str,
    hf_token: Optional[str],
    eval_seed: int,
    results_csv: str,
    sparsity_tag: str,
) -> None:
    _add_syspath(ROOT / "baselines" / "LLM-Streamline-main")
    sparsity_tag = _normalize_sparsity_tag(sparsity_tag)

    if argv and argv[0] == "--":
        argv = argv[1:]
    has_output_dir = any(
        a == "--output_dir" or a.startswith("--output_dir=") or a == "--output-dir" or a.startswith("--output-dir=")
        for a in argv
    )
    temp_output_dir: Optional[Path] = None
    if not has_output_dir:
        temp_output_dir = Path(tempfile.gettempdir()) / f"subfit_streamline_{int(time.time())}_{os.getpid()}"
        argv = argv + ["--output_dir", str(temp_output_dir)]
        LOGGER.info("%s temporary output_dir=%s", _tag("STREAMLINE"), temp_output_dir)

    if mode != "mseloss":
        raise ValueError("Only Streamline mode 'mseloss' is used by the public release configs.")
    from LLM_Streamline.train_mseloss import run, parse_hf_args  # type: ignore
    entry = "mseloss_entry.py"
    suffix = "llm-streamline-mseloss"

    sys.argv = [entry] + argv
    args, _training_args = parse_hf_args()
    LOGGER.info(
        "%s model=%s | mode=%s | sparsity=%s | cache=%s | output=%s",
        _tag("STREAMLINE"),
        args.model_name,
        mode,
        sparsity_tag,
        args.cache_dir,
        results_csv,
    )
    if _result_exists(results_csv, args.model_name, sparsity_tag, "streamline"):
        LOGGER.info(
            "%s Existing result | csv=%s | model=%s | sparsity=%s | method=%s",
            _tag("SKIP"),
            results_csv,
            args.model_name,
            sparsity_tag,
            "streamline",
        )
        sys.exit(0)
    compression_start = time.perf_counter()
    model_obj = run()
    runtime_sec = time.perf_counter() - compression_start
    out_dir = getattr(_training_args, "output_dir", None)
    if out_dir and (out_dir != "./pruned_model" or temp_output_dir is not None):
        pruned_path = out_dir
    else:
        pruned_path = f"{args.model_name}-{suffix}"
    tokenizer_for_eval, eval_datasets, eval_names = _prepare_aligned_common_eval(
        tokenizer_source=args.model_name,
        eval_seq_len=eval_seq_len,
        cache_dir=cache_dir,
        hf_token=hf_token,
        eval_seed=eval_seed,
    )
    ppl_by_dataset = _run_common_eval(
        model_path=pruned_path,
        seq_len=eval_seq_len,
        device=device,
        cache_dir=cache_dir,
        hf_token=hf_token,
        skip_downstream=skip_downstream,
        model_obj=model_obj,
        tokenizer_obj=tokenizer_for_eval,
        eval_datasets_obj=eval_datasets,
        eval_dataset_names_obj=eval_names,
        model_name_for_downstream=args.model_name,
    )
    _append_result_row(
        results_csv,
        {
            "model": args.model_name,
            "sparsity": sparsity_tag,
            "pruning_method": "streamline",
            "ppl_lambada_openai": ppl_by_dataset.get("lambada_openai", "NA"),
            "ppl_c4": ppl_by_dataset.get("c4", "NA"),
            "ppl_wikitext2": ppl_by_dataset.get("wikitext2", "NA"),
            **{k: v for k, v in ppl_by_dataset.items() if k.startswith("down_") or k == "downstream_avg"},
            "runtime_sec": f"{runtime_sec:.4f}",
        },
    )
    LOGGER.info("%s Saved row -> %s", _tag("RESULT"), results_csv)
    _cleanup_streamline_artifacts(pruned_path)
    LOGGER.info("%s streamline run completed.", _tag("DONE"))


def _cleanup_streamline_artifacts(pruned_path: str) -> None:
    """
    Remove the saved Streamline model directory and orphan empty namespace folders
    (e.g. `meta-llama/`) created by model names containing slashes.
    """
    candidates = [Path(pruned_path)]
    rooted = ROOT / pruned_path
    if rooted not in candidates:
        candidates.append(rooted)

    removed = False
    for path in candidates:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=False)
            LOGGER.info("%s Removed Streamline artifact: %s", _tag("CLEANUP"), path)
            removed = True

            # Remove empty parent directories up to ROOT.
            parent = path.parent
            while parent != ROOT and parent.exists():
                try:
                    parent.rmdir()
                    LOGGER.info("%s Removed empty parent directory: %s", _tag("CLEANUP"), parent)
                    parent = parent.parent
                except OSError:
                    break
            break

    if not removed:
        LOGGER.warning("%s Streamline artifact not found for cleanup: %s", _tag("WARN"), pruned_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run external pruning baselines with the public SUBFIT evaluation protocol.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="baseline", required=True)

    p_replaceme = sub.add_parser(
        "replaceme",
        help="Run ReplaceMe baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_replaceme.add_argument("--config", type=str, required=True, help="Path to the ReplaceMe YAML config.")
    p_replaceme.add_argument("--model", type=str, required=True, help="Hugging Face model id used for compression/evaluation.")
    p_replaceme.add_argument("--layers-to-skip", type=int, default=None, help="Number of layers removed by ReplaceMe.")
    p_replaceme.add_argument("--eval-seq-len", type=int, default=2048, help="Sequence length for final perplexity evaluation.")
    p_replaceme.add_argument("--cache-dir", default="llm_weights/", help="Hugging Face cache directory.")
    p_replaceme.add_argument("--hf-token", default=os.getenv("HF_TOKEN"), help="Hugging Face token; defaults to HF_TOKEN.")
    p_replaceme.add_argument("--results-csv", default=DEFAULT_RESULTS_CSV, help="CSV file where metrics are appended.")
    p_replaceme.add_argument("--sparsity-tag", default=os.getenv("SPARSITY", "NA"), help="Sparsity label written to the CSV.")
    p_replaceme.add_argument(
        "--config-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override one ReplaceMe YAML config value. Values are parsed as YAML scalars.",
    )
    p_replaceme.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        metavar="baseline_args",
        help="Optional raw arguments reserved for the underlying ReplaceMe code.",
    )

    p_stream = sub.add_parser(
        "streamline",
        help="Run LLM-Streamline baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_stream.add_argument("--mode", choices=["mseloss"], default="mseloss", help="Streamline training objective used by release configs.")
    p_stream.add_argument("--eval-seq-len", type=int, default=2048, help="Sequence length for final perplexity evaluation.")
    p_stream.add_argument("--cache-dir", default="llm_weights/", help="Hugging Face cache directory.")
    p_stream.add_argument("--hf-token", default=os.getenv("HF_TOKEN"), help="Hugging Face token; defaults to HF_TOKEN.")
    p_stream.add_argument("--results-csv", default=DEFAULT_RESULTS_CSV, help="CSV file where metrics are appended.")
    p_stream.add_argument("--sparsity-tag", default=os.getenv("SPARSITY", "NA"), help="Sparsity label written to the CSV.")
    p_stream.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        metavar="streamline_args",
        help="Raw arguments forwarded to the underlying Streamline entry point after '--'.",
    )

    return parser


def main() -> None:
    _configure_runtime_output()
    _configure_cache_dir()
    parser = build_parser()
    args = parser.parse_args()

    if args.baseline == "replaceme":
        run_replaceme(
            config_path=args.config,
            model_override=args.model,
            layers_to_skip_override=args.layers_to_skip,
            config_overrides=args.config_override,
            eval_seq_len=args.eval_seq_len,
            skip_downstream=False,
            device="cuda",
            cache_dir=args.cache_dir,
            hf_token=args.hf_token,
            eval_seed=DEFAULT_EVAL_SEED,
            results_csv=args.results_csv,
            sparsity_tag=args.sparsity_tag,
        )
    elif args.baseline == "streamline":
        run_streamline(
            mode=args.mode,
            argv=args.args,
            eval_seq_len=args.eval_seq_len,
            skip_downstream=False,
            device="cuda",
            cache_dir=args.cache_dir,
            hf_token=args.hf_token,
            eval_seed=DEFAULT_EVAL_SEED,
            results_csv=args.results_csv,
            sparsity_tag=args.sparsity_tag,
        )

if __name__ == "__main__":
    main()
