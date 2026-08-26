
import os
import random
import sys

import torch
from datasets import load_dataset
from typing import Dict, List, Optional, Tuple, Union
from tqdm import tqdm
from .datasets import get_data
from transformers import PreTrainedTokenizerBase as Tok

_COLOR_ENABLED = sys.stdout.isatty() and os.getenv("NO_COLOR") is None
_RESET = "\033[0m"
_BOLD = "\033[1m"
_CYAN = "\033[36m"


def _paint(text: str, color: str = "", *, bold: bool = False) -> str:
    if not _COLOR_ENABLED:
        return text
    prefix = _BOLD if bold else ""
    prefix += color
    return f"{prefix}{text}{_RESET}"


def _data_log(message: str) -> None:
    print(f"{_paint('[DATA]', _CYAN, bold=True)} {message}", flush=True)


def _fmt_tokens(value: int) -> str:
    return f"{int(value):,}"


# ───────────── loader SlimPajama (≈ C4‐like) ──────────────
def _get_slimpajama(
    num_tokens: int,
    seq_len: int,
    tok: Tok,
    pool_multiplier: float = 8.0,
    pool_min_docs: int = 512,
) -> List[torch.Tensor]:
    # Keep SlimPajama source aligned with Streamline baseline.
    ds = load_dataset(
        "DKYoon/SlimPajama-6B",
        split="train",
        streaming=True,
    )  # stream to avoid materializing all shards
    target_windows = max(1, num_tokens // seq_len)
    ds = ds.shuffle(seed=1, buffer_size=min(10_000, target_windows * 4))
    _data_log(f"SlimPajama streaming | target_windows={target_windows} | tokens={_fmt_tokens(num_tokens)}")

    target_windows = max(1, num_tokens // seq_len)
    pool_target_docs = max(int(target_windows * pool_multiplier), pool_min_docs)
    candidates = []
    pbar = tqdm(total=pool_target_docs, desc="[DATA] SlimPajama candidate docs", leave=False, colour="cyan" if _COLOR_ENABLED else None)
    for ex in ds:
        toks = tok(ex["text"], add_special_tokens=False)["input_ids"]
        if toks:
            candidates.append(toks)
            pbar.update(1)
        if len(candidates) >= pool_target_docs:
            break
    pbar.close()
    if not candidates:
        _data_log("SlimPajama collected windows=0")
        return []
    candidates.sort(key=len, reverse=True)
    windows: List[torch.Tensor] = []
    for toks in candidates:
        tensor = torch.tensor(toks, dtype=torch.long).unsqueeze(0)
        for s in range(0, tensor.size(1), seq_len):
            chunk = tensor[:, s : s + seq_len]
            if chunk.size(1) == seq_len:
                windows.append(chunk)
                if len(windows) >= target_windows:
                    break
        if len(windows) >= target_windows:
            break
    _data_log(f"SlimPajama collected windows={len(windows)} | pool_docs={len(candidates)}")
    return windows


def _get_slimpajama_first(
    num_tokens: int,
    seq_len: int,
    tok: Tok,
) -> List[torch.Tensor]:
    target_windows = max(1, num_tokens // seq_len)
    ds = load_dataset(
        "DKYoon/SlimPajama-6B",
        split="train",
        streaming=True,
    )
    _data_log(f"SlimPajama first-N | target_windows={target_windows} | tokens={_fmt_tokens(num_tokens)}")
    windows: List[torch.Tensor] = []
    for ex in ds:
        toks = tok(ex["text"], add_special_tokens=False)["input_ids"]
        if not toks:
            continue
        tensor = torch.tensor(toks, dtype=torch.long).unsqueeze(0)
        for s in range(0, tensor.size(1), seq_len):
            chunk = tensor[:, s : s + seq_len]
            if chunk.size(1) == seq_len:
                windows.append(chunk)
                if len(windows) >= target_windows:
                    break
        if len(windows) >= target_windows:
            break
    _data_log(f"SlimPajama collected windows={len(windows)}")
    return windows

def _slimorca_text_with_prefix(ex: dict, tok: Tok) -> Optional[Tuple[str, str]]:
    conversations = ex.get("conversations")
    if not conversations or len(conversations) < 2:
        return None

    idx = 0 if conversations[0].get("from") == "human" else 1
    if idx + 1 >= len(conversations):
        return None
    user_turn = conversations[idx]
    assistant_turn = conversations[idx + 1]
    user_content = user_turn.get("value") or user_turn.get("content") or ""
    assistant_content = assistant_turn.get("value") or assistant_turn.get("content") or ""
    if not user_content or not assistant_content:
        return None

    dialog = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content},
    ]
    user_only_dialog = [{"role": "user", "content": user_content}]
    try:
        full_text = tok.apply_chat_template(dialog, tokenize=False)
    except Exception:
        full_text = f"user: {user_content}\nassistant: {assistant_content}"
    try:
        user_prefix = tok.apply_chat_template(
            user_only_dialog,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        user_prefix = f"user: {user_content}\nassistant:"
    return full_text, user_prefix


def _select_and_pad_slimorca_window(
    toks: List[int],
    assistant_mask: List[int],
    seq_len: int,
    pad_id: int,
    mode: str = "start",
    seed: int = 42,
    sample_idx: int = 0,
) -> Dict[str, torch.Tensor]:
    mode = str(mode or "start").strip().lower()
    if mode not in {"start", "random", "assistant", "boundary_random"}:
        mode = "start"
    real_len = len(toks)
    max_start = max(0, real_len - seq_len)
    if mode == "start" or max_start == 0:
        start = 0
    elif mode == "random":
        rng = random.Random(int(seed) + int(sample_idx))
        start = rng.randint(0, max_start)
    elif mode == "boundary_random":
        pos = [i for i, v in enumerate(assistant_mask) if v]
        if pos:
            first = int(pos[0])
            lo = max(0, first - seq_len + 1)
            hi = min(max_start, first - 1)
            if lo <= hi:
                rng = random.Random(int(seed) + int(sample_idx))
                start = rng.randint(lo, hi)
            else:
                rng = random.Random(int(seed) + int(sample_idx))
                start = rng.randint(0, max_start)
        else:
            rng = random.Random(int(seed) + int(sample_idx))
            start = rng.randint(0, max_start)
    else:
        pos = [i for i, v in enumerate(assistant_mask) if v]
        if pos:
            mid = (pos[0] + pos[-1]) // 2
            start = max(0, min(max_start, mid - seq_len // 2))
        else:
            rng = random.Random(int(seed) + int(sample_idx))
            start = rng.randint(0, max_start)

    end = min(real_len, start + seq_len)
    toks_crop = toks[start:end]
    asst_crop = assistant_mask[start:end]
    attn_crop = [1] * len(toks_crop)
    if len(toks_crop) < seq_len:
        pad_len = seq_len - len(toks_crop)
        toks_crop = toks_crop + [pad_id] * pad_len
        asst_crop = asst_crop + [0] * pad_len
        attn_crop = attn_crop + [0] * pad_len
    return {
        "input_ids": torch.tensor(toks_crop, dtype=torch.long).unsqueeze(0),
        "attention_mask": torch.tensor(attn_crop, dtype=torch.long).unsqueeze(0),
        "assistant_mask": torch.tensor(asst_crop, dtype=torch.long).unsqueeze(0),
    }


def _get_slimorca_first(
    num_tokens: int,
    seq_len: int,
    tok: Tok,
) -> List[torch.Tensor]:
    target_windows = max(1, num_tokens // seq_len)
    ds = load_dataset(
        "Open-Orca/SlimOrca",
        split="train",
        streaming=True,
    )
    _data_log(f"SlimOrca first-N | target_windows={target_windows} | tokens={_fmt_tokens(num_tokens)}")
    windows: List[torch.Tensor] = []
    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    for ex in ds:
        rendered = _slimorca_text_with_prefix(ex, tok)
        if not rendered:
            continue
        text, user_prefix = rendered
        # Align instruct calibration with ReplaceMe behavior:
        # one sequence per sample, truncated to max_length=seq_len.
        toks = tok(
            text,
            max_length=seq_len,
            truncation=True,
            add_special_tokens=True,
        )["input_ids"]
        prefix_toks = tok(
            user_prefix,
            max_length=seq_len,
            truncation=True,
            add_special_tokens=True,
        )["input_ids"]
        if len(toks) < 2:
            continue
        real_len = len(toks)
        assistant_start = min(real_len, len(prefix_toks))
        assistant_mask = [0] * assistant_start + [1] * (real_len - assistant_start)
        attention_mask = [1] * real_len
        # Keep fixed-length windows for stable batching in downstream loaders.
        if len(toks) < seq_len:
            pad_len = seq_len - len(toks)
            toks = toks + [pad_id] * pad_len
            assistant_mask = assistant_mask + [0] * pad_len
            attention_mask = attention_mask + [0] * pad_len
        windows.append(
            {
                "input_ids": torch.tensor(toks, dtype=torch.long).unsqueeze(0),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long).unsqueeze(0),
                "assistant_mask": torch.tensor(assistant_mask, dtype=torch.long).unsqueeze(0),
            }
        )
        if len(windows) >= target_windows:
            break
    _data_log(f"SlimOrca collected windows={len(windows)}")
    return windows


def _get_slimorca_first_fullseq(
    num_tokens: int,
    seq_len: int,
    tok: Tok,
    window_selection_mode: str = "start",
    seed: int = 42,
) -> List[torch.Tensor]:
    target_windows = max(1, num_tokens // seq_len)
    ds = load_dataset(
        "Open-Orca/SlimOrca",
        split="train",
        streaming=True,
    )
    _data_log(
        f"SlimOrca first-N full-seq | target_windows={target_windows} | "
        f"tokens={_fmt_tokens(num_tokens)} | mode={window_selection_mode}"
    )
    windows: List[torch.Tensor] = []
    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    for sample_idx, ex in enumerate(ds):
        rendered = _slimorca_text_with_prefix(ex, tok)
        if not rendered:
            continue
        text, user_prefix = rendered
        toks = tok(
            text,
            truncation=False,
            add_special_tokens=True,
        )["input_ids"]
        prefix_toks = tok(
            user_prefix,
            truncation=False,
            add_special_tokens=True,
        )["input_ids"]
        if len(toks) < 2:
            continue
        real_len = len(toks)
        assistant_start = min(real_len, len(prefix_toks))
        assistant_mask = [0] * assistant_start + [1] * (real_len - assistant_start)
        windows.append(
            _select_and_pad_slimorca_window(
                toks=toks,
                assistant_mask=assistant_mask,
                seq_len=seq_len,
                pad_id=pad_id,
                mode=window_selection_mode,
                seed=seed,
                sample_idx=sample_idx,
            )
        )
        if len(windows) >= target_windows:
            break
    _data_log(f"SlimOrca collected windows={len(windows)}")
    return windows


def _get_slimpajama_random(
    num_tokens: int,
    seq_len: int,
    tok: Tok,
    seed: int = 1,
) -> List[torch.Tensor]:
    target_windows = max(1, num_tokens // seq_len)
    ds = load_dataset(
        "DKYoon/SlimPajama-6B",
        split="train",
        streaming=True,
    )
    ds = ds.shuffle(seed=seed, buffer_size=min(10_000, target_windows * 4))
    _data_log(f"SlimPajama random | target_windows={target_windows} | tokens={_fmt_tokens(num_tokens)}")
    windows: List[torch.Tensor] = []
    for ex in ds:
        toks = tok(ex["text"], add_special_tokens=False)["input_ids"]
        if not toks:
            continue
        tensor = torch.tensor(toks, dtype=torch.long).unsqueeze(0)
        for s in range(0, tensor.size(1), seq_len):
            chunk = tensor[:, s : s + seq_len]
            if chunk.size(1) == seq_len:
                windows.append(chunk)
                if len(windows) >= target_windows:
                    break
        if len(windows) >= target_windows:
            break
    _data_log(f"SlimPajama collected windows={len(windows)}")
    return windows


# ───────────── api principale ──────────────
def build_mixed_calib_dataset(tokenizer:Tok,
                              seq_len:int,
                              lm_sets:List[str],
                              tokens_per_lm_set:Union[int, Dict[str, int]] = 250_000,
                              lm_dataset_size_map: Optional[Dict[str, int]] = None,
                              lm_pool_multiplier: float = 8.0,
                              lm_pool_min_docs: int = 512,
                              slimpajama_sampling: str = "longest",
                              slimorca_full_seq_windowing: bool = False,
                              slimorca_window_selection_mode: str = "start"):
    """
    Restituisce una lista di tensori [1, seq_len] concatenando tutti
    i dataset richiesti. È già pronta per WindowedDataset.
    """
    calib=[]
    source_counts: Dict[str, int] = {}

    lm_dataset_size_map = lm_dataset_size_map or {}
    for name in lm_sets:
        before = len(calib)
        if isinstance(tokens_per_lm_set, dict):
            lm_tokens = int(tokens_per_lm_set.get(name, 0))
        else:
            lm_tokens = int(tokens_per_lm_set)
        if lm_tokens <= 0:
            source_counts[name] = 0
            _data_log(f"Skipping {name} | tokens={lm_tokens}")
            continue
        _data_log(f"Building calibration windows | source={name}")
        if name=="slimpajama":
            if slimpajama_sampling == "random":
                calib += _get_slimpajama_random(
                    lm_tokens,
                    seq_len,
                    tokenizer,
                )
            elif slimpajama_sampling == "first":
                calib += _get_slimpajama_first(
                    lm_tokens,
                    seq_len,
                    tokenizer,
                )
            else:
                calib += _get_slimpajama(
                    lm_tokens,
                    seq_len,
                    tokenizer,
                    pool_multiplier=lm_pool_multiplier,
                    pool_min_docs=lm_pool_min_docs,
                )
        elif name == "slimorca":
            if slimorca_full_seq_windowing:
                calib += _get_slimorca_first_fullseq(
                    lm_tokens,
                    seq_len,
                    tokenizer,
                    window_selection_mode=slimorca_window_selection_mode,
                    seed=42,
                )
            else:
                calib += _get_slimorca_first(
                    lm_tokens,
                    seq_len,
                    tokenizer,
                )
        else:
            # usa i tuoi loader originali   (train=True!)
            windows = get_data(name, lm_tokens, seq_len,
                               tokenizer, train=True,
                               dataset_size=lm_dataset_size_map.get(name))
            calib += windows
        source_counts[name] = len(calib) - before
        _data_log(f"{name} added={len(calib) - before} | running_total={len(calib)}")

    random.shuffle(calib)
    counts = ", ".join(f"{name}={count}" for name, count in source_counts.items())
    _data_log(f"Final calibration mix | {counts}")
    _data_log(f"Total windows={len(calib)} | tokens={_fmt_tokens(len(calib) * seq_len)}")
    return calib
