import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from tqdm import tqdm
from types import MethodType
from typing import Dict, List, Tuple, Optional, Union
from torch.nn.utils.rnn import pad_sequence
import math
import gc
import os
import sys


from .utilities import maskModel
from .utilities import * 

# Reproducibility

PASS0_ATTN_ROBUST_LAMBDA = 0.3
PASS1_ROBUST_LAMBDA = 0.5
PASS1_FIT_WEIGHT = 0.5
PASS0_ATTN_PROTECT_FIRST_N = 3
PASS0_ATTN_PROTECT_LAST_N = 2
ATTN_REPL_MODE = "diag_lowrank"
MLP_REPL_MODE = "diag_lowrank_shared"
_COLOR_ENABLED = sys.stdout.isatty() and os.getenv("NO_COLOR") is None
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_COLORS = {
    "SETUP": "\033[36m",
    "ATTN-SELECT": "\033[34m",
    "ATTN-FIT": "\033[35m",
    "MLP-SELECT": "\033[33m",
    "MLP-FIT": "\033[32m",
    "WARN": "\033[31m",
}
_TQDM_COLORS = {
    "ATTN-SELECT": "blue",
    "ATTN-FIT": "magenta",
    "MLP-SELECT": "yellow",
    "MLP-FIT": "green",
}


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


def _step(label: str, message: str) -> None:
    tag = _paint(f"[{label}]", _COLORS.get(label, ""), bold=True)
    print(f"{tag} {message}", flush=True)


def _warn(message: str) -> None:
    tag = _paint("[WARN]", _COLORS["WARN"], bold=True)
    print(f"{tag} {message}", flush=True)


def _fmt_layers(layers: List[int]) -> str:
    return "[" + ", ".join(str(x) for x in layers) + "]"


def _bar_color(label: str) -> Optional[str]:
    return _TQDM_COLORS.get(label) if _COLOR_ENABLED else None


def _print_legend() -> None:
    print("", flush=True)
    print(_paint("SUBFIT pipeline", bold=True), flush=True)
    print(
        "  "
        + "  ".join(
            _paint(f"[{label}]", color, bold=True)
            for label, color in [
                ("SETUP", _COLORS["SETUP"]),
                ("ATTN-SELECT", _COLORS["ATTN-SELECT"]),
                ("ATTN-FIT", _COLORS["ATTN-FIT"]),
                ("MLP-SELECT", _COLORS["MLP-SELECT"]),
                ("MLP-FIT", _COLORS["MLP-FIT"]),
            ]
        ),
        flush=True,
    )


class WindowedDataset(Dataset):
    """
    A Dataset that returns exactly one calibration window per sequence.

    window_selection_mode:
      - start: always take the prefix window [0:W]
      - random: take a deterministic random crop per sequence index
      - assistant: prefer a crop centered on the assistant span, fallback to random
      - boundary_random: random crop constrained to include the first assistant token
    """
    def __init__(
        self,
        base: Dataset,
        window_size: int = 128,
        windows_per_seq: int = 1,
        window_selection_mode: str = "start",
        seed: int = 42,
        emit_window_size_metadata: bool = False,
    ):
        self.base = base
        self.W = window_size
        self.K = windows_per_seq
        self.window_selection_mode = str(window_selection_mode or "start").strip().lower()
        self.seed = int(seed)
        self.emit_window_size_metadata = bool(emit_window_size_metadata)

        assert self.K == 1, "For this simplified version, we only support windows_per_seq=1."
        if self.window_selection_mode not in {"start", "random", "assistant", "boundary_random"}:
            raise ValueError(
                f"Unsupported window_selection_mode={self.window_selection_mode}; "
                "expected one of: start, random, assistant, boundary_random"
            )

    def __len__(self) -> int:
        return len(self.base)

    def _choose_window_start(self, idx: int, seq_len: int, assistant_t: torch.Tensor) -> int:
        max_start = max(0, int(seq_len) - int(self.W))
        if max_start <= 0:
            return 0
        mode = self.window_selection_mode
        if mode == "start":
            return 0
        if mode == "random":
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed + int(idx))
            return int(torch.randint(0, max_start + 1, (1,), generator=gen).item())
        if mode == "boundary_random":
            assistant_bool = assistant_t > 0
            if bool(assistant_bool.any()):
                pos = assistant_bool.nonzero(as_tuple=False).reshape(-1)
                first = int(pos[0].item())
                lo = max(0, first - self.W + 1)
                hi = min(max_start, first - 1)
                if lo <= hi:
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(self.seed + int(idx))
                    return int(torch.randint(lo, hi + 1, (1,), generator=gen).item())
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed + int(idx))
            return int(torch.randint(0, max_start + 1, (1,), generator=gen).item())
        assistant_bool = assistant_t > 0
        if bool(assistant_bool.any()):
            pos = assistant_bool.nonzero(as_tuple=False).reshape(-1)
            first = int(pos[0].item())
            last = int(pos[-1].item())
            mid = (first + last) // 2
            start = max(0, min(max_start, mid - self.W // 2))
            return int(start)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + int(idx))
        return int(torch.randint(0, max_start + 1, (1,), generator=gen).item())

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.base[idx]
        if isinstance(sample, dict):
            toks_raw = sample.get("input_ids", None)
            if toks_raw is None:
                raise KeyError("Expected key 'input_ids' in calibration sample dict.")
            attn_raw = sample.get("attention_mask", None)
            assistant_raw = sample.get("assistant_mask", None)
        else:
            toks_raw = sample
            attn_raw = None
            assistant_raw = None

        toks_t = toks_raw if torch.is_tensor(toks_raw) else torch.tensor(toks_raw, dtype=torch.long)
        if toks_t.dim() == 2 and toks_t.size(0) == 1:
            toks_t = toks_t.squeeze(0)
        elif toks_t.dim() > 1:
            toks_t = toks_t.reshape(-1)
        toks_t = toks_t.to(dtype=torch.long)
        L = int(toks_t.numel())

        if attn_raw is None:
            attn_t = torch.ones(L, dtype=torch.long)
        else:
            attn_t = attn_raw if torch.is_tensor(attn_raw) else torch.tensor(attn_raw, dtype=torch.long)
            if attn_t.dim() == 2 and attn_t.size(0) == 1:
                attn_t = attn_t.squeeze(0)
            elif attn_t.dim() > 1:
                attn_t = attn_t.reshape(-1)
            attn_t = attn_t.to(dtype=torch.long)
            if attn_t.numel() != L:
                attn_t = torch.ones(L, dtype=torch.long)

        if assistant_raw is None:
            assistant_t = torch.zeros(L, dtype=torch.long)
        else:
            assistant_t = assistant_raw if torch.is_tensor(assistant_raw) else torch.tensor(assistant_raw, dtype=torch.long)
            if assistant_t.dim() == 2 and assistant_t.size(0) == 1:
                assistant_t = assistant_t.squeeze(0)
            elif assistant_t.dim() > 1:
                assistant_t = assistant_t.reshape(-1)
            assistant_t = assistant_t.to(dtype=torch.long)
            if assistant_t.numel() != L:
                assistant_t = torch.zeros(L, dtype=torch.long)

        start = self._choose_window_start(idx=idx, seq_len=L, assistant_t=assistant_t)
        end = min(L, start + self.W)
        ids_crop = toks_t[start:end]
        attn_crop = attn_t[start:end]
        assistant_crop = assistant_t[start:end]

        out = {
            "input_ids": ids_crop,
            "attention_mask": attn_crop,
            "assistant_mask": assistant_crop,
        }
        if self.emit_window_size_metadata:
            out["__window_size__"] = torch.tensor(int(self.W), dtype=torch.long)
        return out


def pad_collate_with_assistant(batch, window_size=1024):
    meta_window = None
    if batch and isinstance(batch[0], dict) and "__window_size__" in batch[0]:
        meta_window = int(batch[0]["__window_size__"])
    if meta_window is not None:
        window_size = meta_window
    ids = [b["input_ids"] for b in batch]
    masks = [b["attention_mask"] for b in batch]
    assistant = [b.get("assistant_mask", torch.zeros_like(b["attention_mask"])) for b in batch]

    ids_p = pad_sequence(ids, batch_first=True, padding_value=0)
    masks_p = pad_sequence(masks, batch_first=True, padding_value=0)
    asst_p = pad_sequence(assistant, batch_first=True, padding_value=0)

    if ids_p.size(1) < window_size:
        pad_len = window_size - ids_p.size(1)
        ids_p = F.pad(ids_p, (0, pad_len), value=0)
        masks_p = F.pad(masks_p, (0, pad_len), value=0)
        asst_p = F.pad(asst_p, (0, pad_len), value=0)
    else:
        ids_p = ids_p[:, :window_size]
        masks_p = masks_p[:, :window_size]
        asst_p = asst_p[:, :window_size]

    valid = masks_p.sum(dim=1) > 0
    return ids_p[valid], masks_p[valid], asst_p[valid]


def _assistant_token_weights(
    assistant_flat: torch.Tensor,
    n_tokens: int,
    *,
    assistant_weight: float,
    non_assistant_weight: float,
    device: torch.device,
) -> torch.Tensor:
    aw = float(assistant_weight)
    nw = float(non_assistant_weight)
    if n_tokens <= 0:
        return torch.empty(0, dtype=torch.float32, device=device)
    if assistant_flat.numel() != n_tokens:
        return torch.full((n_tokens,), nw, dtype=torch.float32, device=device)
    assistant_flat = assistant_flat.to(device=device, dtype=torch.bool)
    return torch.where(
        assistant_flat,
        torch.full((n_tokens,), aw, dtype=torch.float32, device=device),
        torch.full((n_tokens,), nw, dtype=torch.float32, device=device),
    )


def _collate_varlen_token_tensors(batch):
    """
    Collate helper for batches of variable-length token tensors shaped like [1, L] or [L].
    Returns padded input_ids and an explicit attention_mask.
    """
    seqs: List[torch.Tensor] = []
    lengths: List[int] = []
    for sample in batch:
        t = sample
        if isinstance(t, dict):
            t = t.get("input_ids", t)
        if not torch.is_tensor(t):
            continue
        if t.dim() == 2 and t.size(0) == 1:
            t = t.squeeze(0)
        elif t.dim() > 1:
            t = t.reshape(-1)
        t = t.to(dtype=torch.long, device="cpu")
        if t.numel() == 0:
            continue
        seqs.append(t)
        lengths.append(int(t.numel()))

    if not seqs:
        return (
            torch.zeros((0, 0), dtype=torch.long),
            torch.zeros((0, 0), dtype=torch.long),
        )

    input_ids = pad_sequence(seqs, batch_first=True, padding_value=0)
    attention_mask = torch.zeros_like(input_ids)
    for i, ln in enumerate(lengths):
        attention_mask[i, :ln] = 1
    return input_ids, attention_mask


class ResidualDiagLowRankBypass(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        gate: torch.Tensor,
        bias: torch.Tensor,
        x_mean: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer("gate", gate.reshape(1, 1, hidden_size))
        self.register_buffer("bias", bias.reshape(1, 1, hidden_size))
        self.register_buffer("x_mean", x_mean.reshape(1, 1, hidden_size))
        self.register_buffer("v", v)  # [r, H]
        self.register_buffer("w", w)  # [r, H]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = x * self.gate + self.bias
        if self.v.numel() == 0:
            return delta
        xc = x - self.x_mean
        t = torch.matmul(xc, self.v.t())
        low_rank = torch.matmul(t, self.w)
        return delta + low_rank


def _get_mlp_input_norm(layer: nn.Module) -> nn.Module:
    """
    Return the norm module feeding the MLP.
    Llama/Qwen/DeepSeek use post_attention_layernorm; Phi-style blocks use input_layernorm.
    """
    if hasattr(layer, "post_attention_layernorm"):
        return layer.post_attention_layernorm
    if hasattr(layer, "input_layernorm"):
        return layer.input_layernorm
    raise AttributeError(
        f"Layer {layer.__class__.__name__} has no supported MLP input norm "
        "(expected pre_feedforward_layernorm, post_attention_layernorm "
        "or input_layernorm)."
    )


def _get_attn_input_norm(layer: nn.Module) -> nn.Module:
    """
    Return the norm module feeding attention.
    Llama/Phi use input_layernorm, OPT uses self_attn_layer_norm.
    """
    if hasattr(layer, "input_layernorm"):
        return layer.input_layernorm
    if hasattr(layer, "self_attn_layer_norm"):
        return layer.self_attn_layer_norm
    raise AttributeError(
        f"Layer {layer.__class__.__name__} has no supported attention input norm "
        "(expected input_layernorm or self_attn_layer_norm)."
    )


def _get_mlp_output_linear(layer: nn.Module) -> nn.Linear:
    """
    Return the output linear module in the MLP block.
    Llama/Mistral use down_proj, Phi uses fc2.
    """
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        raise AttributeError(f"Layer {layer.__class__.__name__} has no .mlp module.")
    if hasattr(mlp, "down_proj"):
        return mlp.down_proj
    if hasattr(mlp, "fc2"):
        return mlp.fc2
    raise AttributeError(
        f"MLP {mlp.__class__.__name__} has no supported output linear "
        "(expected down_proj or fc2)."
    )


def _apply_attn_output_postprocess(layer: nn.Module, out: torch.Tensor) -> torch.Tensor:
    return out


def _apply_mlp_output_postprocess(layer: nn.Module, out: torch.Tensor) -> torch.Tensor:
    return out


def replaceModel(
    model: nn.Module,
    attnMask: List[int],
    mlpMask: List[int],
    attn_repl: Union[None, nn.Module, Dict[int, nn.Module]],
    mlp_repl: Union[None, nn.Module, Dict[int, nn.Module]],
) -> nn.Module:
    """
    Monkey-patch selected blocks of a Llama model *in-place*.

    Parameters
    ----------
    attnMask : List[int]
        1 = replace that block's attention; 0 = keep original.
    mlpMask  : List[int]
        1 = replace that block's MLP;      0 = keep original.
    """
    L = len(model.model.layers)
    assert len(attnMask) == L and len(mlpMask) == L

    for i, layer in enumerate(model.model.layers):
        # ---------- ATTENTION ----------
        if attnMask[i]:
            layer.self_attn._orig_forward = layer.self_attn.forward
            if isinstance(attn_repl, dict):
                current_attn_repl = attn_repl.get(i, None)
            else:
                current_attn_repl = attn_repl
            if current_attn_repl is None:
                continue

            def new_attn_forward(self, hidden_states, *args, _repl=current_attn_repl, **kwargs):
                # Replacement predicts delta wrt attention input.
                delta = _repl(hidden_states)
                attn_out = hidden_states + delta
                # Preserve model-specific attention return arity to avoid unpack errors.
                out_arity = getattr(self, "_repl_out_arity", None)
                if out_arity is None:
                    try:
                        with torch.no_grad():
                            ref = self._orig_forward(hidden_states, *args, **kwargs)
                    except Exception:
                        ref = None
                    if isinstance(ref, (tuple, list)):
                        out_arity = max(1, int(len(ref)))
                    else:
                        out_arity = 1
                    self._repl_out_arity = out_arity
                if int(out_arity) <= 1:
                    return attn_out
                return tuple([attn_out] + [None] * (int(out_arity) - 1))

            layer.self_attn.forward = MethodType(new_attn_forward,
                                                 layer.self_attn)

        # ---------- MLP ----------
        if mlpMask[i]:
            layer.mlp._orig_forward = layer.mlp.forward
            if isinstance(mlp_repl, dict):
                current_mlp_repl = mlp_repl.get(i, None)
            else:
                current_mlp_repl = mlp_repl
            if current_mlp_repl is None:
                continue

            def new_mlp_forward(self, hidden_states, *args, _layer_idx=i, _repl=current_mlp_repl, **kwargs):
                # hidden_states is already post_attention_layernorm-ed
                target_ref = next(_repl.parameters(), None)
                if target_ref is None:
                    target_ref = next(_repl.buffers(), None)
                target_dtype = target_ref.dtype if target_ref is not None else hidden_states.dtype
                try:
                    in_dtype = hidden_states.dtype
                    if in_dtype != target_dtype:
                        hs = hidden_states.to(dtype=target_dtype)
                    else:
                        hs = hidden_states
                    mlp_out = _repl(hs, layer_idx=_layer_idx)  # predict Δ
                except TypeError:
                    in_dtype = hidden_states.dtype
                    if in_dtype != target_dtype:
                        hs = hidden_states.to(dtype=target_dtype)
                    else:
                        hs = hidden_states
                    mlp_out = _repl(hs)  # backward-compatible path
                if mlp_out.dtype != hidden_states.dtype:
                    mlp_out = mlp_out.to(dtype=hidden_states.dtype)
                return mlp_out                           # no residual add here

            layer.mlp.forward = MethodType(new_mlp_forward, layer.mlp)

    return model



def _flatten_token_features(out: torch.Tensor) -> torch.Tensor:
    if out.dim() == 3:
        return out.detach().reshape(-1, out.size(-1))
    return out.detach().reshape(-1, out.size(-1))


def _flatten_token_features_masked(
    out: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    flat = _flatten_token_features(out)
    if attn_mask is None:
        return flat
    keep = attn_mask.detach().reshape(-1)
    if keep.numel() != flat.size(0):
        return flat
    keep = keep.to(device=flat.device)
    if keep.dtype != torch.bool:
        keep = keep > 0
    return flat[keep]


def _flatten_token_mask_masked(
    token_mask: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    flat = token_mask.detach().reshape(-1)
    if attn_mask is None:
        return (flat > 0)
    keep = attn_mask.detach().reshape(-1)
    if keep.numel() != flat.numel():
        return (flat > 0)
    keep = keep.to(device=flat.device)
    if keep.dtype != torch.bool:
        keep = keep > 0
    return (flat[keep] > 0)


def _prepare_windowed_sentence_subset(
    data: Dataset,
    window_size: int,
    windows_per_seq: int,
    max_samples: int,
    window_selection_mode: str = "start",
    preserve_window_size: bool = False,
) -> List[torch.Tensor]:
    n_total = len(data)
    n_use = min(n_total, max_samples)
    if n_use < n_total:
        idx = torch.randperm(n_total)[:n_use].tolist()
        base = [data[i] for i in idx]
    else:
        base = data

    windowed = WindowedDataset(
        base,
        window_size=window_size,
        windows_per_seq=windows_per_seq,
        window_selection_mode=window_selection_mode,
        emit_window_size_metadata=preserve_window_size,
    )
    out: List[torch.Tensor] = []
    for i in range(len(windowed)):
        sample = windowed[i]["input_ids"].unsqueeze(0)
        if sample.size(1) >= 2:
            out.append(sample)
    return out


def _select_attention_blocks_pass0(
    model: nn.Module,
    data: Dataset,
    device: torch.device,
    num_attn_to_prune: int,
    window_size: int,
    windows_per_seq: int,
    window_selection_mode: str = "start",
    preserve_window_size: bool = False,
    pass0_samples: int = 2048,
    enforce_non_consecutive: bool = True,
    score_kind: str = "impact",
    robust_lambda: float = 0.5,
    protect_first_n: int = 0,
    protect_last_n: int = 0,
    batch_size: int = 1,
) -> List[int]:
    if num_attn_to_prune <= 0:
        return []
    if batch_size <= 0:
        raise ValueError("pass0 attention batch_size must be > 0")
    score_kind_eff = str(score_kind or "").strip().lower()
    if score_kind_eff != "impact":
        raise ValueError("Only pass0 attention score_kind='impact' is supported by the final SUBFIT pipeline.")

    calib_samples = _prepare_windowed_sentence_subset(
        data,
        window_size=window_size,
        windows_per_seq=windows_per_seq,
        max_samples=pass0_samples,
        window_selection_mode=window_selection_mode,
        preserve_window_size=preserve_window_size,
    )
    _step(
        "ATTN-SELECT",
        f"Scoring {num_attn_to_prune} Attention blocks on {len(calib_samples)} calibration windows "
        f"(score={score_kind_eff}, robust_lambda={robust_lambda}, protected_prefix={protect_first_n}, "
        f"protected_suffix={protect_last_n}, batch_size={batch_size}).",
    )
    if len(calib_samples) == 0:
        return []

    model.eval().to(device)
    num_blocks = len(model.model.layers)
    score_sum = {i: 0.0 for i in range(num_blocks)}
    score_sq_sum = {i: 0.0 for i in range(num_blocks)}
    score_cnt = {i: 0 for i in range(num_blocks)}
    attn_residual_cache: Dict[int, torch.Tensor] = {}
    attn_out_cache: Dict[int, torch.Tensor] = {}
    hooks = []

    def _make_pre_hook(cache: Dict[int, torch.Tensor], idx: int):
        def _hook(_mod, inp, kwargs=None):
            if kwargs is not None and isinstance(kwargs, dict):
                hs = kwargs.get("hidden_states", None)
                if hs is not None:
                    cache[idx] = hs.detach()
                    return
            if len(inp) == 0:
                return
            cache[idx] = inp[0].detach()
        return _hook

    def _make_out_hook(cache: Dict[int, torch.Tensor], idx: int):
        def _hook(_mod, _inp, out):
            if isinstance(out, tuple):
                out = out[0]
            cache[idx] = out.detach()
        return _hook

    for i, layer in enumerate(model.model.layers):
        attn_norm_mod = _get_attn_input_norm(layer)
        hooks.append(attn_norm_mod.register_forward_pre_hook(_make_pre_hook(attn_residual_cache, i), with_kwargs=True))
        hooks.append(layer.self_attn.register_forward_hook(_make_out_hook(attn_out_cache, i)))

    loader = DataLoader(
        calib_samples,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_varlen_token_tensors,
    )
    with torch.no_grad():
        for input_ids, attn_mask in tqdm(
            loader,
            desc="[ATTN-SELECT] scoring",
            colour=_bar_color("ATTN-SELECT"),
            dynamic_ncols=True,
        ):
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            if input_ids.numel() == 0:
                continue
            _ = model.model(input_ids, attention_mask=attn_mask, output_hidden_states=False)
            for i in range(num_blocks):
                r = attn_residual_cache.get(i)
                a = attn_out_cache.get(i)
                if r is None or a is None:
                    continue
                a_eff = _apply_attn_output_postprocess(model.model.layers[i], a)
                r_flat = _flatten_token_features_masked(r, attn_mask).to(dtype=torch.float32)
                a_eff_flat = _flatten_token_features_masked(a_eff, attn_mask).to(dtype=torch.float32)
                y_flat = _flatten_token_features_masked(r + a_eff, attn_mask).to(dtype=torch.float32)
                if r_flat.numel() == 0 or a_eff_flat.numel() == 0 or y_flat.numel() == 0:
                    continue
                r_n = F.normalize(r_flat, dim=1, p=2)
                ry_n = F.normalize(y_flat, dim=1, p=2)
                cos_res = (r_n * ry_n).sum(dim=1).clamp(-1.0, 1.0)
                delta_norm = torch.linalg.vector_norm(a_eff_flat, ord=2, dim=1)
                base_norm = torch.linalg.vector_norm(r_flat, ord=2, dim=1)
                impact = (1.0 - cos_res).clamp_min(0.0) * (delta_norm / (base_norm + 1e-6))
                token_score = -impact
                score_sum[i] += token_score.sum().item()
                score_sq_sum[i] += (token_score * token_score).sum().item()
                score_cnt[i] += token_score.numel()
            attn_residual_cache.clear()
            attn_out_cache.clear()

    for h in hooks:
        h.remove()

    scores = []
    for i in range(num_blocks):
        if score_cnt[i] > 0:
            mean_i = score_sum[i] / score_cnt[i]
            var_i = max(0.0, score_sq_sum[i] / score_cnt[i] - mean_i * mean_i)
            std_i = math.sqrt(var_i)
            robust_i = mean_i - robust_lambda * std_i
            scores.append((robust_i, i))
    scores.sort(reverse=True)
    protect_n = max(0, int(protect_first_n))
    protect_last = max(0, int(protect_last_n))
    if protect_n > 0:
        scores = [(sc, li) for (sc, li) in scores if li >= protect_n]
        _step("ATTN-SELECT", f"Protected prefix layers: [0..{protect_n - 1}].")
    if protect_last > 0:
        last_start = max(0, num_blocks - protect_last)
        scores = [(sc, li) for (sc, li) in scores if li < last_start]
        _step("ATTN-SELECT", f"Protected suffix layers: [{last_start}..{num_blocks - 1}].")
    if len(scores) < num_attn_to_prune:
        _warn(
            f"Requested {num_attn_to_prune} Attention removals but only "
            f"{len(scores)} candidates remain after protection; reducing target."
        )
    target_attn = min(num_attn_to_prune, len(scores))

    selected: List[int] = []
    for score, li in scores:
        if len(selected) >= target_attn:
            break
        if enforce_non_consecutive and any(abs(li - s) == 1 for s in selected):
            continue
        selected.append(li)

    if len(selected) < target_attn:
        for score, li in scores:
            if len(selected) >= target_attn:
                break
            if li in selected:
                continue
            selected.append(li)

    attn_mask = [1 if i in selected else 0 for i in range(num_blocks)]
    mlp_mask = [0] * num_blocks
    if selected:
        maskModel(model, attn_mask=attn_mask, mlp_mask=mlp_mask)
    _step("ATTN-SELECT", f"Selected Attention layers: {_fmt_layers(selected)}.")
    return selected


def _select_layers_pass1(
    model: nn.Module,
    data: Dataset,
    device: torch.device,
    target_blocks: int,
    window_size: int,
    windows_per_seq: int,
    window_selection_mode: str = "start",
    preserve_window_size: bool = False,
    pass1_samples: int = 2048,
    batch_size: int = 1,
    score_kind: str = "shared_impact_fit",
    robust_lambda: float = 0.5,
    fit_weight: float = 0.5,
) -> Tuple[List[int], List[Tuple[float, int]]]:
    n_total = len(data)
    n_use = min(n_total, pass1_samples)
    if n_use < n_total:
        idx = torch.randperm(n_total)[:n_use].tolist()
        data_use = [data[i] for i in idx]
    else:
        data_use = data

    score_kind_eff = str(score_kind or "").strip().lower()
    if score_kind_eff not in {"cosine", "shared_impact_fit"}:
        raise ValueError("Only pass1 score kinds 'cosine' and 'shared_impact_fit' are supported by the final SUBFIT pipeline.")
    _step(
        "MLP-SELECT",
        f"Scoring {target_blocks} MLP blocks on {len(data_use)} calibration windows "
        f"(score={score_kind_eff}, robust_lambda={robust_lambda}, fit_weight={fit_weight}).",
    )
    windowed = WindowedDataset(data_use, window_size=window_size, windows_per_seq=windows_per_seq, window_selection_mode=window_selection_mode, emit_window_size_metadata=preserve_window_size)
    loader = DataLoader(windowed, batch_size=batch_size, collate_fn=pad_collate_with_assistant)
    model.eval().to(device)

    L = len(model.model.layers)
    low = 3
    high = max(low, L - 1)
    score_sum = {i: 0.0 for i in range(low, high)}
    score_sq_sum = {i: 0.0 for i in range(low, high)}
    score_cnt = {i: 0 for i in range(low, high)}
    mlp_residual_cache: Dict[int, torch.Tensor] = {}
    mlp_input_cache: Dict[int, torch.Tensor] = {}
    mlp_cache: Dict[int, torch.Tensor] = {}
    hooks = []

    def _make_pre_hook(cache: Dict[int, torch.Tensor], idx: int):
        def _hook(_mod, inp, kwargs=None):
            if kwargs is not None and isinstance(kwargs, dict):
                hs = kwargs.get("hidden_states", None)
                if hs is not None:
                    cache[idx] = hs.detach()
                    return
            if len(inp) == 0:
                return
            cache[idx] = inp[0].detach()
        return _hook

    def _make_out_hook(cache: Dict[int, torch.Tensor], idx: int):
        def _hook(_mod, _inp, out):
            cache[idx] = out.detach()
        return _hook

    for i, layer in enumerate(model.model.layers):
        norm_mod = _get_mlp_input_norm(layer)
        mlp_out_mod = _get_mlp_output_linear(layer)
        hooks.append(norm_mod.register_forward_pre_hook(_make_pre_hook(mlp_residual_cache, i), with_kwargs=True))
        hooks.append(layer.mlp.register_forward_pre_hook(_make_pre_hook(mlp_input_cache, i), with_kwargs=True))
        hooks.append(mlp_out_mod.register_forward_hook(_make_out_hook(mlp_cache, i)))

    with torch.no_grad():
        for input_ids, attn_mask, assistant_mask in tqdm(
            loader,
            desc="[MLP-SELECT] scoring",
            colour=_bar_color("MLP-SELECT"),
            dynamic_ncols=True,
        ):
            input_ids, attn_mask = input_ids.to(device), attn_mask.to(device)
            assistant_mask = assistant_mask.to(device)
            if input_ids.numel() == 0:
                continue
            _ = model.model(input_ids, attention_mask=attn_mask, output_hidden_states=False)
            batch_layer_data: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for i in range(low, high):
                r = mlp_residual_cache.get(i)
                x_in = mlp_input_cache.get(i)
                y = mlp_cache.get(i)
                if r is None or y is None:
                    continue
                res = _flatten_token_features_masked(r, attn_mask).to(dtype=torch.float32)
                x_flat = (
                    _flatten_token_features_masked(x_in, attn_mask).to(dtype=torch.float32)
                    if x_in is not None
                    else res
                )
                mlp_out_raw = _flatten_token_features_masked(y, attn_mask).to(dtype=torch.float32)
                mlp_out_eff = _flatten_token_features_masked(
                    _apply_mlp_output_postprocess(model.model.layers[i], y),
                    attn_mask,
                ).to(dtype=torch.float32)
                assistant_flat = _flatten_token_mask_masked(assistant_mask, attn_mask)
                if res.numel() == 0 or mlp_out_raw.numel() == 0 or x_flat.numel() == 0:
                    continue
                if x_flat.size(0) != res.size(0):
                    x_flat = res
                if assistant_flat.numel() != x_flat.size(0):
                    assistant_flat = torch.zeros(x_flat.size(0), dtype=torch.bool, device=x_flat.device)
                batch_layer_data[i] = (res, x_flat, mlp_out_raw, mlp_out_eff, assistant_flat)

            shared_basis = None
            if score_kind_eff == "shared_impact_fit":
                shared_x_chunks: List[torch.Tensor] = []
                for _li, (_res, x_flat, mlp_out_raw, _mlp_out_eff, assistant_flat) in batch_layer_data.items():
                    x_fit = x_flat[assistant_flat] if assistant_flat.any() else x_flat
                    if x_fit.size(0) < 8:
                        continue
                    n_train = max(4, int(0.8 * x_fit.size(0)))
                    n_train = min(n_train, x_fit.size(0) - 2)
                    if n_train < 4:
                        continue
                    idx = torch.randperm(x_fit.size(0), device=x_fit.device)
                    x_tr = x_fit[idx[:n_train]]
                    xc_tr = x_tr - x_tr.mean(dim=0)
                    if xc_tr.numel() > 0:
                        shared_x_chunks.append(xc_tr)
                if shared_x_chunks:
                    x_all = torch.cat(shared_x_chunks, dim=0)
                    shared_rank = min(64, int(x_all.size(1)), max(1, int(x_all.size(0)) - 1))
                    if shared_rank > 0:
                        xctxc = x_all.t().matmul(x_all)
                        _eigvals, eigvecs = torch.linalg.eigh(xctxc)
                        shared_basis = eigvecs[:, -shared_rank:]

            for i in range(low, high):
                layer_data = batch_layer_data.get(i)
                if layer_data is None:
                    continue
                res, x_flat, mlp_out_raw, mlp_out_eff, assistant_flat = layer_data
                res_plus_mlp = res + mlp_out_eff
                r_n = F.normalize(res, dim=1, p=2)
                y_n = F.normalize(res_plus_mlp, dim=1, p=2)
                cos_ry = (r_n * y_n).sum(dim=1).clamp(-1.0, 1.0)
                delta_norm = torch.linalg.vector_norm(mlp_out_eff, ord=2, dim=1)
                base_norm = torch.linalg.vector_norm(res, ord=2, dim=1)
                impact = (1.0 - cos_ry).clamp_min(0.0) * (delta_norm / (base_norm + 1e-6))

                if score_kind_eff == "cosine":
                    token_score = cos_ry
                else:
                    delta_target = mlp_out_eff
                    n = int(delta_target.size(0))
                    if n < 8 or shared_basis is None or shared_basis.numel() == 0:
                        token_score = -impact
                    else:
                        n_train = max(4, int(0.8 * n))
                        n_train = min(n_train, n - 2)
                        idx = torch.randperm(n, device=delta_target.device)
                        tr = idx[:n_train]
                        x_tr = x_flat[tr]
                        y_tr = delta_target[tr]
                        mx = x_tr.mean(dim=0)
                        my = y_tr.mean(dim=0)
                        xc = x_tr - mx
                        yc = y_tr - my
                        num = (xc * yc).sum(dim=0)
                        den = (xc * xc).sum(dim=0) + 1e-6
                        gate = (num / den).clamp(-3.0, 3.0)
                        bias = my - gate * mx
                        residual_tr = y_tr - (x_tr * gate + bias)

                        basis = shared_basis.to(device=x_flat.device, dtype=x_flat.dtype)
                        t_tr = (x_tr - mx).matmul(basis)
                        r_shared = int(t_tr.size(1))
                        if r_shared <= 0:
                            y_hat_all = x_flat * gate + bias
                        else:
                            eye = torch.eye(r_shared, device=t_tr.device, dtype=t_tr.dtype)
                            ttt = t_tr.t().matmul(t_tr) + 1e-6 * eye
                            ttr = t_tr.t().matmul(residual_tr)
                            w_shared = torch.linalg.solve(ttt, ttr)
                            t_all = (x_flat - mx).matmul(basis)
                            y_hat_all = x_flat * gate + bias + t_all.matmul(w_shared)

                        mse_fit_all = ((y_hat_all - delta_target) ** 2).mean(dim=1)
                        mse_zero_all = (delta_target ** 2).mean(dim=1)
                        fit_gain_all = 1.0 - (mse_fit_all / (mse_zero_all + 1e-6))
                        useless = -impact
                        useless_n = (useless - useless.mean()) / (useless.std(unbiased=False) + 1e-6)
                        fit_n = (fit_gain_all - fit_gain_all.mean()) / (fit_gain_all.std(unbiased=False) + 1e-6)
                        w_fit = float(max(0.0, min(1.0, fit_weight)))
                        token_score = (1.0 - w_fit) * useless_n + w_fit * fit_n

                score_sum[i] += token_score.sum().item()
                score_sq_sum[i] += (token_score * token_score).sum().item()
                score_cnt[i] += token_score.numel()
            mlp_residual_cache.clear()
            mlp_input_cache.clear()
            mlp_cache.clear()

    for h in hooks:
        h.remove()

    scores = []
    for i in range(low, high):
        if score_cnt[i] > 0:
            mean_i = score_sum[i] / score_cnt[i]
            var_i = max(0.0, score_sq_sum[i] / score_cnt[i] - mean_i * mean_i)
            std_i = math.sqrt(var_i)
            robust_i = mean_i - robust_lambda * std_i
            scores.append((robust_i, i))

    scores.sort(reverse=True)
    to_rm = [i for _, i in scores[:target_blocks]]
    _step("MLP-SELECT", f"Selected MLP layers: {_fmt_layers(to_rm)}.")
    return to_rm, scores


@torch.no_grad()
def _fit_mlp_diag_lowrank_shared_streaming(
    model: nn.Module,
    data: Dataset,
    device: torch.device,
    selected_layers: List[int],
    window_size: int,
    windows_per_seq: int,
    rank: int,
    ridge: float,
    window_selection_mode: str = "start",
    preserve_window_size: bool = False,
    batch_size: int = 16,
    assistant_weight: float = 1.0,
    non_assistant_weight: float = 1.0,
) -> Dict[int, Dict[str, torch.Tensor]]:
    if not selected_layers:
        return {}
    if batch_size <= 0:
        raise ValueError("mlp streaming batch_size must be > 0")

    _step(
        "MLP-FIT",
        f"Fitting {MLP_REPL_MODE} replacements for MLP layers {_fmt_layers(selected_layers)} "
        f"on {len(data)} calibration windows (rank={rank}, ridge={ridge:g}, batch_size={batch_size}, "
        f"assistant_weight={float(assistant_weight):.3f}, non_assistant_weight={float(non_assistant_weight):.3f}).",
    )
    windowed = WindowedDataset(data, window_size=window_size, windows_per_seq=windows_per_seq, window_selection_mode=window_selection_mode, emit_window_size_metadata=preserve_window_size)
    loader = DataLoader(windowed, batch_size=batch_size, collate_fn=pad_collate_with_assistant, shuffle=False)
    model.eval().to(device)

    hooks = []
    ln_cache: Dict[int, torch.Tensor] = {}
    mlp_cache: Dict[int, torch.Tensor] = {}

    def _make_hook(cache: Dict[int, torch.Tensor], idx: int):
        def _hook(_mod, _inp, out):
            cache[idx] = out.detach()
        return _hook

    for i in selected_layers:
        layer = model.model.layers[i]
        norm_mod = _get_mlp_input_norm(layer)
        mlp_out_mod = _get_mlp_output_linear(layer)
        hooks.append(norm_mod.register_forward_hook(_make_hook(ln_cache, i)))
        hooks.append(mlp_out_mod.register_forward_hook(_make_hook(mlp_cache, i)))

    stats: Dict[int, Dict[str, object]] = {}
    for li in selected_layers:
        stats[li] = {
            "count": 0,
            "sum_x": None,
            "sum_y": None,
            "sum_xx_diag": None,
            "sum_xy_diag": None,
            "sum_xxt": None,
        }

    # Pass 1: means, affine stats, shared covariance.
    for input_ids, attn_mask, assistant_mask in tqdm(
        loader,
        desc="[MLP-FIT] stats pass 1/2",
        colour=_bar_color("MLP-FIT"),
        dynamic_ncols=True,
    ):
        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)
        assistant_mask = assistant_mask.to(device)
        if input_ids.numel() == 0:
            continue
        _ = model.model(input_ids, attention_mask=attn_mask, output_hidden_states=False)
        for li in selected_layers:
            x = ln_cache.get(li)
            y = mlp_cache.get(li)
            if x is None or y is None:
                continue
            xf = _flatten_token_features_masked(x, attn_mask).to(dtype=torch.float32)
            yf = _flatten_token_features_masked(
                _apply_mlp_output_postprocess(model.model.layers[li], y),
                attn_mask,
            ).to(dtype=torch.float32)
            af = _flatten_token_mask_masked(assistant_mask, attn_mask)
            if xf.numel() == 0 or yf.numel() == 0:
                continue
            weights = _assistant_token_weights(
                af,
                int(xf.size(0)),
                assistant_weight=assistant_weight,
                non_assistant_weight=non_assistant_weight,
                device=xf.device,
            )
            weight_sum = float(weights.sum().item())
            if weight_sum <= 0.0:
                continue
            w_col = weights.unsqueeze(-1)
            st = stats[li]
            st["count"] = float(st["count"]) + weight_sum
            sx = (xf * w_col).sum(dim=0, dtype=torch.float64).cpu()
            sy = (yf * w_col).sum(dim=0, dtype=torch.float64).cpu()
            sxx = ((xf * xf) * w_col).sum(dim=0, dtype=torch.float64).cpu()
            sxy = ((xf * yf) * w_col).sum(dim=0, dtype=torch.float64).cpu()
            xxt = xf.t().matmul(xf * w_col).to(dtype=torch.float64).cpu()
            st["sum_x"] = sx if st["sum_x"] is None else st["sum_x"] + sx
            st["sum_y"] = sy if st["sum_y"] is None else st["sum_y"] + sy
            st["sum_xx_diag"] = sxx if st["sum_xx_diag"] is None else st["sum_xx_diag"] + sxx
            st["sum_xy_diag"] = sxy if st["sum_xy_diag"] is None else st["sum_xy_diag"] + sxy
            st["sum_xxt"] = xxt if st["sum_xxt"] is None else st["sum_xxt"] + xxt
        ln_cache.clear()
        mlp_cache.clear()

    for h in hooks:
        h.remove()

    valid_layers: List[int] = []
    base_params: Dict[int, Dict[str, torch.Tensor]] = {}
    cov_shared = None
    hidden_size = None
    for li in selected_layers:
        st = stats[li]
        n = float(st["count"])
        if n <= 0:
            continue
        sum_x = st["sum_x"]
        sum_y = st["sum_y"]
        sum_xx = st["sum_xx_diag"]
        sum_xy = st["sum_xy_diag"]
        sum_xxt = st["sum_xxt"]
        mx = (sum_x / n).to(dtype=torch.float32)
        my = (sum_y / n).to(dtype=torch.float32)
        num = (sum_xy - (sum_x * sum_y) / n).to(dtype=torch.float32)
        den = (sum_xx - (sum_x * sum_x) / n + float(ridge)).to(dtype=torch.float32)
        gate = (num / den).clamp(-3.0, 3.0)
        bias = my - gate * mx
        centered_cov = sum_xxt - torch.outer(sum_x, sum_x) / n
        cov_shared = centered_cov if cov_shared is None else cov_shared + centered_cov
        hidden_size = int(gate.numel())
        base_params[li] = {
            "gate": gate.cpu(),
            "bias": bias.cpu(),
            "x_mean": mx.cpu(),
        }
        valid_layers.append(li)

    if not valid_layers:
        return {}

    r = max(0, min(int(rank), int(hidden_size)))
    if r == 0:
        shared_v = torch.empty((0, hidden_size), dtype=torch.float32)
        out = {
            li: {
                "gate": p["gate"],
                "bias": p["bias"],
                "x_mean": p["x_mean"],
                "v": shared_v,
                "w": torch.empty((0, hidden_size), dtype=torch.float32),
            }
            for li, p in base_params.items()
        }
    else:
        eigvals, eigvecs = torch.linalg.eigh(cov_shared)
        basis = eigvecs[:, -r:]
        shared_v = basis.t().to(dtype=torch.float32).contiguous()

        # Re-register hooks for pass 2.
        ln_cache.clear()
        mlp_cache.clear()
        hooks = []
        for i in selected_layers:
            layer = model.model.layers[i]
            norm_mod = _get_mlp_input_norm(layer)
            mlp_out_mod = _get_mlp_output_linear(layer)
            hooks.append(norm_mod.register_forward_hook(_make_hook(ln_cache, i)))
            hooks.append(mlp_out_mod.register_forward_hook(_make_hook(mlp_cache, i)))

        ttt_by_layer: Dict[int, torch.Tensor] = {
            li: torch.zeros((r, r), dtype=torch.float64) for li in valid_layers
        }
        ttr_by_layer: Dict[int, torch.Tensor] = {
            li: torch.zeros((r, hidden_size), dtype=torch.float64) for li in valid_layers
        }

        for input_ids, attn_mask, assistant_mask in tqdm(
            loader,
            desc="[MLP-FIT] stats pass 2/2",
            colour=_bar_color("MLP-FIT"),
            dynamic_ncols=True,
        ):
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            if input_ids.numel() == 0:
                continue
            _ = model.model(input_ids, attention_mask=attn_mask, output_hidden_states=False)
            for li in valid_layers:
                x = ln_cache.get(li)
                y = mlp_cache.get(li)
                if x is None or y is None:
                    continue
                xf = _flatten_token_features_masked(x, attn_mask).to(dtype=torch.float32)
                yf = _flatten_token_features_masked(
                    _apply_mlp_output_postprocess(model.model.layers[li], y),
                    attn_mask,
                ).to(dtype=torch.float32)
                if xf.numel() == 0 or yf.numel() == 0:
                    continue
                af = _flatten_token_mask_masked(assistant_mask, attn_mask)
                weights = _assistant_token_weights(
                    af,
                    int(xf.size(0)),
                    assistant_weight=assistant_weight,
                    non_assistant_weight=non_assistant_weight,
                    device=xf.device,
                )
                if float(weights.sum().item()) <= 0.0:
                    continue
                p = base_params[li]
                gate = p["gate"].to(device=xf.device, dtype=torch.float32)
                bias = p["bias"].to(device=xf.device, dtype=torch.float32)
                x_mean = p["x_mean"].to(device=xf.device, dtype=torch.float32)
                residual = yf - (xf * gate + bias)
                t = (xf - x_mean).matmul(shared_v.to(device=xf.device).t())
                w_col = weights.unsqueeze(-1)
                ttt_by_layer[li] += t.t().matmul(t * w_col).to(dtype=torch.float64).cpu()
                ttr_by_layer[li] += t.t().matmul(residual * w_col).to(dtype=torch.float64).cpu()
            ln_cache.clear()
            mlp_cache.clear()

        for h in hooks:
            h.remove()

        out: Dict[int, Dict[str, torch.Tensor]] = {}
        eye = torch.eye(r, dtype=torch.float64)
        for li in valid_layers:
            w = torch.linalg.solve(ttt_by_layer[li] + float(ridge) * eye, ttr_by_layer[li]).to(dtype=torch.float32)
            out[li] = {
                "gate": base_params[li]["gate"],
                "bias": base_params[li]["bias"],
                "x_mean": base_params[li]["x_mean"],
                "v": shared_v.clone(),
                "w": w,
            }
        _step("MLP-FIT", f"Fitted replacement parameters for layers {_fmt_layers(sorted(out))}.")

    return out


@torch.no_grad()
def _fit_attention_diag_lowrank_streaming(
    model: nn.Module,
    data: Dataset,
    device: torch.device,
    selected_layers: List[int],
    window_size: int,
    windows_per_seq: int,
    window_selection_mode: str = "start",
    preserve_window_size: bool = False,
    rank: int = 8,
    ridge: float = 1e-6,
    accum_on_device: bool = False,
    assistant_weight: float = 1.0,
    non_assistant_weight: float = 1.0,
) -> Dict[int, Dict[str, torch.Tensor]]:
    if not selected_layers:
        return {}
    stats_device = device if accum_on_device else torch.device("cpu")
    accum_dtype = torch.float32 if accum_on_device else torch.float64
    _step(
        "ATTN-FIT",
        f"Fitting {ATTN_REPL_MODE} replacements for Attention layers {_fmt_layers(selected_layers)} "
        f"on {len(data)} calibration windows (rank={rank}, ridge={ridge:g}, "
        f"stats_device={stats_device}, accum_dtype={str(accum_dtype).replace('torch.', '')}, "
        f"assistant_weight={float(assistant_weight):.3f}, non_assistant_weight={float(non_assistant_weight):.3f}).",
    )
    windowed = WindowedDataset(data, window_size=window_size, windows_per_seq=windows_per_seq, window_selection_mode=window_selection_mode, emit_window_size_metadata=preserve_window_size)
    loader = DataLoader(windowed, batch_size=1, collate_fn=pad_collate_with_assistant)
    model.eval().to(device)

    attn_in_cache: Dict[int, torch.Tensor] = {}
    attn_out_cache: Dict[int, torch.Tensor] = {}
    hooks = []

    def _make_pre_hook(cache: Dict[int, torch.Tensor], idx: int):
        def _hook(_mod, inp, kwargs=None):
            if kwargs is not None and isinstance(kwargs, dict):
                hs = kwargs.get("hidden_states", None)
                if hs is not None:
                    cache[idx] = hs.detach()
                    return
            if len(inp) == 0:
                return
            cache[idx] = inp[0].detach()
        return _hook

    def _make_out_hook(cache: Dict[int, torch.Tensor], idx: int):
        def _hook(_mod, _inp, out):
            if isinstance(out, tuple):
                out = out[0]
            cache[idx] = out.detach()
        return _hook

    for i in selected_layers:
        layer = model.model.layers[i]
        hooks.append(layer.self_attn.register_forward_pre_hook(_make_pre_hook(attn_in_cache, i), with_kwargs=True))
        hooks.append(layer.self_attn.register_forward_hook(_make_out_hook(attn_out_cache, i)))

    stats: Dict[int, Dict[str, torch.Tensor]] = {}
    n_samples: Dict[int, float] = {}

    with torch.no_grad():
        for input_ids, attn_mask, assistant_mask in tqdm(
            loader,
            desc="[ATTN-FIT] stats",
            colour=_bar_color("ATTN-FIT"),
            dynamic_ncols=True,
        ):
            input_ids, attn_mask = input_ids.to(device), attn_mask.to(device)
            assistant_mask = assistant_mask.to(device)
            if input_ids.numel() == 0:
                continue
            # Use decoder backbone directly to avoid allocating full-vocab logits [B, T, V].
            _ = model.model(input_ids, attention_mask=attn_mask, output_hidden_states=False)

            for i in selected_layers:
                x = attn_in_cache.get(i)
                a = attn_out_cache.get(i)
                if x is None or a is None:
                    continue
                xf = _flatten_token_features_masked(x, attn_mask).to(dtype=torch.float32)
                af = _flatten_token_features_masked(a, attn_mask).to(dtype=torch.float32)
                if xf.numel() == 0 or af.numel() == 0:
                    continue
                yf = af - xf
                if xf.numel() == 0:
                    continue
                assistant_flat = _flatten_token_mask_masked(assistant_mask, attn_mask)
                weights = _assistant_token_weights(
                    assistant_flat,
                    int(xf.size(0)),
                    assistant_weight=assistant_weight,
                    non_assistant_weight=non_assistant_weight,
                    device=xf.device,
                )
                weight_sum = float(weights.sum().item())
                if weight_sum <= 0.0:
                    continue
                w_col = weights.unsqueeze(-1)

                h = xf.size(-1)
                if i not in stats:
                    stats[i] = {
                        "sx": torch.zeros(h, dtype=accum_dtype, device=stats_device),
                        "sy": torch.zeros(h, dtype=accum_dtype, device=stats_device),
                        "sxx": torch.zeros(h, dtype=accum_dtype, device=stats_device),
                        "sxy": torch.zeros(h, dtype=accum_dtype, device=stats_device),
                        "xtx": torch.zeros((h, h), dtype=accum_dtype, device=stats_device),
                        "xty": torch.zeros((h, h), dtype=accum_dtype, device=stats_device),
                    }
                    n_samples[i] = 0.0

                st = stats[i]
                st["sx"] += (xf * w_col).sum(dim=0).to(device=stats_device, dtype=accum_dtype)
                st["sy"] += (yf * w_col).sum(dim=0).to(device=stats_device, dtype=accum_dtype)
                st["sxx"] += ((xf * xf) * w_col).sum(dim=0).to(device=stats_device, dtype=accum_dtype)
                st["sxy"] += ((xf * yf) * w_col).sum(dim=0).to(device=stats_device, dtype=accum_dtype)
                st["xtx"] += xf.t().matmul(xf * w_col).to(device=stats_device, dtype=accum_dtype)
                st["xty"] += xf.t().matmul(yf * w_col).to(device=stats_device, dtype=accum_dtype)
                n_samples[i] += weight_sum

            attn_in_cache.clear()
            attn_out_cache.clear()

    for h in hooks:
        h.remove()

    params: Dict[int, Dict[str, torch.Tensor]] = {}
    for i in selected_layers:
        st = stats.get(i, None)
        n = n_samples.get(i, 0.0)
        if st is None or n <= 0:
            continue
        sx, sy = st["sx"], st["sy"]
        sxx, sxy = st["sxx"], st["sxy"]
        xtx, xty = st["xtx"], st["xty"]

        mx = sx / n
        my = sy / n
        var = sxx - n * mx * mx
        cov = sxy - n * mx * my
        gate = (cov / (var + ridge)).clamp(-3.0, 3.0)
        bias = my - gate * mx

        hdim = gate.numel()
        r = max(0, min(int(rank), hdim))
        if r == 0:
            v = torch.empty(0, hdim, dtype=torch.float32)
            w = torch.empty(0, hdim, dtype=torch.float32)
        else:
            xctxc = xtx - torch.outer(sx, sx) / n
            eigvals, eigvecs = torch.linalg.eigh(xctxc)
            basis = eigvecs[:, -r:]  # [H, r]
            v = basis.t().to(dtype=torch.float32).contiguous()  # [r, H]

            basis_accum = basis.to(dtype=xtx.dtype)
            diag_gate = torch.diag(gate.to(dtype=xtx.dtype))
            bias_accum = bias.to(dtype=xtx.dtype)
            xtr = xty - xtx.matmul(diag_gate) - torch.outer(sx, bias_accum)
            sr = sy - gate.to(dtype=xtx.dtype) * sx - n * bias_accum

            mxv = basis_accum.t().matmul(mx)
            ttr = basis_accum.t().matmul(xctxc).matmul(basis_accum)
            ttr = ttr + ridge * torch.eye(r, dtype=xtx.dtype, device=xtx.device)
            tr = basis_accum.t().matmul(xtr) - torch.outer(mxv, sr)
            w = torch.linalg.solve(ttr, tr).to(dtype=torch.float32)

        params[i] = {
            "gate": gate.to(dtype=torch.float32),
            "bias": bias.to(dtype=torch.float32),
            "x_mean": mx.to(dtype=torch.float32),
            "v": v,
            "w": w,
        }
    _step("ATTN-FIT", f"Fitted replacement parameters for layers {_fmt_layers(sorted(params))}.")

    return params


def _select_layers_and_build_masks(
    model: nn.Module,
    calib_dataset: Dataset,
    target_blocks: int,
    device: torch.device,
    window_size: int = 128,
    windows_per_seq: int = 1,
    window_selection_mode: str = "start",
    preserve_window_size: bool = False,
    to_replace: str = None,
    score_pass1_samples: int = 2048,
    pass1_score_kind: str = "shared_impact_fit",
) -> Tuple[List[int], List[Tuple[float, int]], List[int], List[int]]:
    to_rm, scores = _select_layers_pass1(
        model,
        calib_dataset,
        device,
        target_blocks=target_blocks,
        window_size=window_size,
        windows_per_seq=windows_per_seq,
        window_selection_mode=window_selection_mode,
        preserve_window_size=preserve_window_size,
        pass1_samples=score_pass1_samples,
        score_kind=pass1_score_kind,
        robust_lambda=PASS1_ROBUST_LAMBDA,
        fit_weight=PASS1_FIT_WEIGHT,
    )
    L = len(model.model.layers)
    if to_replace == 'attn':
        attnMask = [1 if i in to_rm else 0 for i in range(L)]
        mlpMask = [0] * L
    elif to_replace == 'mlp':
        mlpMask = [1 if i in to_rm else 0 for i in range(L)]
        attnMask = [0] * L
    else:
        raise ValueError(f"Unknown to_replace={to_replace}")
    return to_rm, scores, attnMask, mlpMask


@torch.no_grad()
def subfit(model: nn.Module, calib_dataset: Dataset, target_blocks: int,
           device: torch.device,
           window_size: int = 2048, windows_per_seq: int = 1,
           window_selection_mode: str = "start",
           preserve_window_size: bool = False,
           seed: int = 42,
           score_pass1_samples: int = 2048,
           pass1_score_kind: str = "shared_impact_fit",
           pass0_attn_samples: int = 2048,
           pass0_attn_score_kind: str = "impact",
           target_sparsity: Optional[float] = None,
           attn_repl_rank: int = 8,
           attn_repl_ridge: float = 1e-6,
           assistant_weight: float = 1.0,
           non_assistant_weight: float = 1.0,
           mlp_repl_rank: int = 256,
           mlp_repl_ridge: float = 1e-6) -> nn.Module:
    set_seed(seed)
    pass0_attn_batch_size = 1 if preserve_window_size else 8
    num_blocks = len(model.model.layers)
    _print_legend()

    if target_sparsity is not None:
        target_blocks_from_sparsity = int(math.ceil(target_sparsity * num_blocks))
        target_blocks_from_sparsity = max(1, min(num_blocks, target_blocks_from_sparsity))
        if target_blocks_from_sparsity != int(target_blocks):
            _step(
                "SETUP",
                f"Rounded target blocks from {target_blocks} to "
                f"{target_blocks_from_sparsity} based on target_sparsity={target_sparsity:.4f}.",
            )
        target_blocks = target_blocks_from_sparsity
    else:
        target_sparsity = target_blocks / max(1, num_blocks)

    target_blocks = int(max(0, min(num_blocks, target_blocks)))
    num_attn_to_prune = target_blocks
    num_mlp_to_prune = target_blocks
    if num_attn_to_prune == 0 and num_mlp_to_prune == 0:
        _step("SETUP", "No blocks selected for pruning; returning original model.")
        return model

    attn_total_params = sum(p.numel() for p in model.model.layers[0].self_attn.parameters())
    mlp_total_params = sum(p.numel() for p in model.model.layers[0].mlp.parameters())
    main_model_total_params = num_blocks * (attn_total_params + mlp_total_params)
    achieved_sparsity = (
        num_attn_to_prune * attn_total_params + num_mlp_to_prune * mlp_total_params
    ) / max(1, main_model_total_params)
    total_submodules = num_attn_to_prune + num_mlp_to_prune
    _step(
        "SETUP",
        f"Target block-equivalents={target_blocks}; removing {num_attn_to_prune} Attention "
        f"and {num_mlp_to_prune} MLP submodules (total={total_submodules}, "
        f"target_sparsity={target_sparsity:.4f}, achieved_sparsity={achieved_sparsity:.4f}).",
    )

    selected_attn = _select_attention_blocks_pass0(
        model=model,
        data=calib_dataset,
        device=device,
        num_attn_to_prune=num_attn_to_prune,
        window_size=window_size,
        windows_per_seq=windows_per_seq,
        window_selection_mode=window_selection_mode,
        preserve_window_size=preserve_window_size,
        pass0_samples=pass0_attn_samples,
        enforce_non_consecutive=False,
        score_kind=pass0_attn_score_kind,
        robust_lambda=PASS0_ATTN_ROBUST_LAMBDA,
        protect_first_n=PASS0_ATTN_PROTECT_FIRST_N,
        protect_last_n=PASS0_ATTN_PROTECT_LAST_N,
        batch_size=pass0_attn_batch_size,
    )
    attn_mask = [1 if i in selected_attn else 0 for i in range(num_blocks)]
    if selected_attn:
        unmaskModel(model, attn_mask, [0] * num_blocks)
        params_by_layer = _fit_attention_diag_lowrank_streaming(
            model=model,
            data=calib_dataset,
            device=device,
            selected_layers=selected_attn,
            window_size=window_size,
            windows_per_seq=windows_per_seq,
            rank=attn_repl_rank,
            ridge=attn_repl_ridge,
            accum_on_device=True,
            assistant_weight=assistant_weight,
            non_assistant_weight=non_assistant_weight,
            window_selection_mode=window_selection_mode,
            preserve_window_size=preserve_window_size,
        )
        if len(params_by_layer) > 0:
            orig = next(model.parameters())
            attn_repl: Dict[int, nn.Module] = {}
            for layer_idx, p in params_by_layer.items():
                repl_layer = ResidualDiagLowRankBypass(
                    p["gate"].numel(),
                    p["gate"],
                    p["bias"],
                    p["x_mean"],
                    p["v"],
                    p["w"],
                )
                attn_repl[layer_idx] = repl_layer.to(device=orig.device, dtype=orig.dtype).eval()
            model = replaceModel(
                model,
                attn_mask,
                [0] * num_blocks,
                attn_repl=attn_repl,
                mlp_repl=None,
            )
            _step("ATTN-FIT", f"Applied Attention replacements for layers {_fmt_layers(sorted(attn_repl))}.")
        else:
            maskModel(model, attn_mask=attn_mask, mlp_mask=[0] * num_blocks)
            _warn("No Attention replacement parameters were fitted; keeping selected Attention layers masked.")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    to_rm, _scores_unused, _attnMask_unused, mlpMask = _select_layers_and_build_masks(
        model=model,
        calib_dataset=calib_dataset,
        target_blocks=num_mlp_to_prune,
        device=device,
        window_size=window_size,
        windows_per_seq=windows_per_seq,
        to_replace="mlp",
        score_pass1_samples=score_pass1_samples,
        pass1_score_kind=pass1_score_kind,
        window_selection_mode=window_selection_mode,
        preserve_window_size=preserve_window_size,
    )
    L = len(model.model.layers)
    maskModel(model, [0] * L, mlpMask)

    unmaskModel(model, [0] * L, mlpMask)
    params_by_layer = _fit_mlp_diag_lowrank_shared_streaming(
        model=model,
        data=calib_dataset,
        device=device,
        selected_layers=to_rm,
        window_size=window_size,
        windows_per_seq=windows_per_seq,
        rank=mlp_repl_rank,
        ridge=mlp_repl_ridge,
        batch_size=16,
        window_selection_mode=window_selection_mode,
        preserve_window_size=preserve_window_size,
        assistant_weight=assistant_weight,
        non_assistant_weight=non_assistant_weight,
    )
    del calib_dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if len(params_by_layer) == 0:
        _warn("No MLP replacement parameters were fitted; keeping selected MLP layers masked.")
        return model

    orig = next(model.parameters())
    mlp_repl: Dict[int, nn.Module] = {}
    for layer_idx, p in params_by_layer.items():
        repl_layer = ResidualDiagLowRankBypass(
            p["gate"].numel(),
            p["gate"],
            p["bias"],
            p["x_mean"],
            p["v"],
            p["w"],
        )
        mlp_repl[layer_idx] = repl_layer.to(device=orig.device, dtype=orig.dtype).eval()
    patched_model = replaceModel(
        model,
        [0] * len(mlpMask),
        mlpMask,
        attn_repl=None,
        mlp_repl=mlp_repl,
    )
    _step("MLP-FIT", f"Applied MLP replacements for layers {_fmt_layers(sorted(mlp_repl))}.")

    return patched_model
