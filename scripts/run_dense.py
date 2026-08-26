#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import gc
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from transformers import AutoTokenizer

from subfit.datasets import get_data
from subfit.evaluation import compute_perplexity, evaluation_downstream
from subfit.utilities import loadModel

torch.set_float32_matmul_precision("high")

ROOT = PROJECT_ROOT
CACHE_ROOT = ROOT / "llm_weights"
DEFAULT_EVAL_SEED = 42
DEFAULT_RESULTS_CSV = "outdir/dense_eval_results.csv"

LOGGER = logging.getLogger("main_dense")
_COLOR_ENABLED = sys.stderr.isatty() and os.getenv("NO_COLOR") is None
_RESET = "\033[0m"
_BOLD = "\033[1m"
_COLORS = {
    "DENSE": "\033[36m",
    "TIME": "\033[2m",
    "DATA": "\033[36m",
    "MODEL": "\033[37m",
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


def timeit(label: str):
    class _Timer:
        def __enter__(self):
            self.t0 = time.perf_counter()
            return self

        def __exit__(self, *_exc):
            elapsed = time.perf_counter() - self.t0
            LOGGER.info("%s %s: %.2f s", _tag("TIME"), label, elapsed)

    return _Timer()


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
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _is_instruct_like_model_name(model_name: str) -> bool:
    lower = str(model_name or "").lower()
    base = lower.split("/")[-1]
    return ("instruct" in lower) or ("chat" in lower) or base.endswith("-it") or base.endswith("_it")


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

    fields = list(existing_fields) if existing_fields else list(base_fields)
    for key in base_fields:
        if key not in fields:
            fields.append(key)
    for key in row.keys():
        if key not in fields:
            fields.append(key)

    rewrite = bool(existing_fields) and fields != existing_fields
    mode = "w" if (not existing_fields or rewrite) else "a"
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
    eval_num_tokens_map: Optional[Dict[str, int]] = None,
) -> List[torch.utils.data.Dataset]:
    eval_sets = eval_sets or ["lambada_openai", "c4", "wikitext2"]
    eval_num_tokens_map = eval_num_tokens_map or {}
    LOGGER.info("%s Preparing final datasets | %s", _tag("EVAL"), ", ".join(eval_sets))
    return [
        get_data(
            name,
            num_tokens=eval_num_tokens_map.get(name, 512_000),
            sequence_length=seq_len,
            tokenizer=tokenizer,
            train=False,
            dataset_size=None,
        )
        for name in eval_sets
    ]


def main() -> None:
    _configure_runtime_output()
    parser = argparse.ArgumentParser(
        description="Evaluate a dense model with the public SUBFIT evaluation protocol.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Hugging Face model id.")
    parser.add_argument("--device", default="cuda", help="Torch device used for evaluation.")
    parser.add_argument("--cache-dir", default="llm_weights/", help="Hugging Face cache directory.")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"), help="Hugging Face token; defaults to HF_TOKEN.")
    parser.add_argument("--eval-seq-len", type=int, default=2048, help="Sequence length for final perplexity evaluation.")
    parser.add_argument("--eval-seed", type=int, default=DEFAULT_EVAL_SEED, help="Random seed used for evaluation setup.")
    parser.add_argument("--results-csv", default=DEFAULT_RESULTS_CSV, help="CSV file where metrics are appended.")
    parser.add_argument("--force", action="store_true", help="Run even if result already exists in the CSV.")
    args = parser.parse_args()

    _configure_cache_dir()
    set_seed(args.eval_seed)
    LOGGER.info("%s model=%s | device=%s | output=%s", _tag("DENSE"), args.model, args.device, args.results_csv)

    if not args.force and _result_exists(args.results_csv, args.model, "dense", "dense"):
        LOGGER.info(
            "%s Existing result | csv=%s | model=%s | sparsity=%s | method=%s",
            _tag("SKIP"),
            args.results_csv,
            args.model,
            "dense",
            "dense",
        )
        return

    with timeit("load tokenizer"):
        tokenizer = AutoTokenizer.from_pretrained(
            args.model,
            trust_remote_code=True,
            use_fast=False,
            token=args.hf_token,
            cache_dir=args.cache_dir,
        )
    eval_names = ["lambada_openai", "c4", "wikitext2"]
    with timeit("load evaluation datasets"):
        eval_datasets = load_eval_datasets(tokenizer, args.eval_seq_len, eval_sets=eval_names)

    runtime_start = time.perf_counter()
    with timeit(f"load model {args.model}"):
        model = loadModel(args.model, args.cache_dir, args.hf_token)
        model.to(args.device)
        model.eval()

    metrics: Dict[str, str] = {}
    if _is_instruct_like_model_name(args.model):
        LOGGER.info("%s Instruct model -> downstream tasks", _tag("EVAL"))
        ds = evaluation_downstream(model, args.model)
        vals = [float(v) for v in ds.values()]
        if vals:
            metrics["downstream_avg"] = f"{(sum(vals) / len(vals)):.6f}"
        for task, value in ds.items():
            metrics[f"down_{task}"] = f"{float(value):.6f}"
    else:
        LOGGER.info("%s Base model -> perplexity only", _tag("EVAL"))
        for name, ds in zip(eval_names, eval_datasets):
            ppl = compute_perplexity(model, ds)
            LOGGER.info("%s %-15s ppl=%.2f", _tag("EVAL"), name, ppl)
            metrics[name] = f"{float(ppl):.6f}"

    runtime_sec = time.perf_counter() - runtime_start
    _append_result_row(
        args.results_csv,
        {
            "model": args.model,
            "sparsity": "dense",
            "pruning_method": "dense",
            "ppl_lambada_openai": metrics.get("lambada_openai", "NA"),
            "ppl_c4": metrics.get("c4", "NA"),
            "ppl_wikitext2": metrics.get("wikitext2", "NA"),
            **{k: v for k, v in metrics.items() if k.startswith("down_") or k == "downstream_avg"},
            "runtime_sec": f"{runtime_sec:.4f}",
        },
    )
    LOGGER.info("%s Saved row -> %s", _tag("RESULT"), args.results_csv)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    LOGGER.info("%s dense run completed.", _tag("DONE"))


if __name__ == "__main__":
    main()
