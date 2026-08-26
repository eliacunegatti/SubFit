#!/usr/bin/env python
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
signal.signal(signal.SIGPIPE, signal.SIG_DFL)
_COLOR_ENABLED = sys.stdout.isatty() and os.getenv("NO_COLOR") is None
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[36m"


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


def _emit(message: str) -> None:
    try:
        print(message, flush=True)
    except BrokenPipeError:
        raise SystemExit(0) from None


def _usage() -> str:
    return (
        "usage: run_experiment.py CONFIG [--run NAME] [--dry-run] [runner args...]\n\n"
        "Loads an experiment JSON and dispatches to scripts/run_dense.py, "
        "scripts/run_subfit.py, or scripts/run_baselines.py."
    )


def _parse_args(argv: List[str]) -> Tuple[Path, Optional[str], bool, List[str]]:
    if len(argv) < 2 or argv[1] in {"-h", "--help"}:
        _emit(_usage())
        raise SystemExit(0 if len(argv) >= 2 else 2)

    config_path = Path(argv[1])
    run_name: Optional[str] = None
    dry_run = os.getenv("DRY_RUN", "").lower() in {"1", "true", "yes"}
    extra_args: List[str] = []

    i = 2
    while i < len(argv):
        arg = argv[i]
        if arg == "--run":
            if i + 1 >= len(argv):
                raise SystemExit("--run requires a value")
            run_name = argv[i + 1]
            i += 2
        elif arg.startswith("--run="):
            run_name = arg.split("=", 1)[1]
            i += 1
        elif arg == "--dry-run":
            dry_run = True
            i += 1
        elif arg == "--":
            extra_args = argv[i + 1 :]
            break
        else:
            extra_args = argv[i:]
            break

    return config_path, run_name, dry_run, extra_args


def _load_config(path: Path) -> Dict[str, Any]:
    config_path = path if path.is_absolute() else PROJECT_ROOT / path
    if not config_path.is_file():
        raise SystemExit(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        try:
            config = json.load(f)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON config {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise SystemExit(f"Invalid config {config_path}: top-level value must be an object.")
    return config


def _validate_config(config: Dict[str, Any], config_path: Path) -> None:
    method = config.get("method")
    if method not in {"dense", "subfit", "replaceme", "streamline"}:
        raise SystemExit(f"Invalid method in {config_path}: {method!r}")
    if "models" not in config or not isinstance(config["models"], list) or not config["models"]:
        raise SystemExit(f"Invalid config {config_path}: expected non-empty 'models' list.")
    if method == "dense":
        if "results_csv" not in config:
            raise SystemExit(f"Invalid dense config {config_path}: missing 'results_csv'.")
        return
    if "sparsities" not in config or not isinstance(config["sparsities"], list) or not config["sparsities"]:
        raise SystemExit(f"Invalid config {config_path}: expected non-empty 'sparsities' list.")
    runs = config.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SystemExit(f"Invalid config {config_path}: expected non-empty 'runs' list.")
    for run in runs:
        name = run.get("name", "<unnamed>")
        if "results_csv" not in run:
            raise SystemExit(f"Invalid run {name!r} in {config_path}: missing 'results_csv'.")
        if method == "replaceme" and "model_configs" not in run:
            raise SystemExit(f"Invalid ReplaceMe run {name!r} in {config_path}: missing 'model_configs'.")
        if method == "streamline" and run.get("mode", "mseloss") != "mseloss":
            raise SystemExit(f"Invalid Streamline run {name!r} in {config_path}: only mode='mseloss' is supported.")


def _selected_runs(config: Dict[str, Any], run_name: Optional[str]) -> List[Dict[str, Any]]:
    runs = config.get("runs") or [{"name": config.get("name", "default"), **config}]
    if run_name is None:
        return list(runs)
    selected = [run for run in runs if run.get("name") == run_name]
    if not selected:
        names = ", ".join(str(run.get("name")) for run in runs)
        raise SystemExit(f"Unknown run '{run_name}'. Available runs: {names}")
    return selected


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser().resolve() if value else default


def _result_path(filename: str) -> str:
    path = Path(filename)
    if path.is_absolute():
        return str(path)
    results_dir = _path_from_env("RESULTS_DIR", PROJECT_ROOT / "outdir")
    return str(results_dir / path)


def _cache_dir() -> str:
    return str(_path_from_env("CACHE_DIR", PROJECT_ROOT / "llm_weights"))


def _python_bin() -> str:
    return os.getenv("PYTHON", "python3")


def _device() -> str:
    return os.getenv("DEVICE", "cuda")


def _hf_token_args() -> List[str]:
    # Child processes inherit HF_TOKEN from the environment. Keeping the token
    # out of the printed command avoids leaking credentials in logs.
    return []


def _arg_value(cmd: List[str], flag: str) -> Optional[str]:
    for i, item in enumerate(cmd):
        if item == flag and i + 1 < len(cmd):
            return cmd[i + 1]
        prefix = flag + "="
        if item.startswith(prefix):
            return item[len(prefix) :]
    return None


def _rel_display(path_value: Optional[str]) -> str:
    if not path_value:
        return "-"
    path = Path(path_value)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _method_from_cmd(cmd: List[str]) -> str:
    for i, item in enumerate(cmd):
        script = Path(item).as_posix()
        if script.endswith("run_dense.py"):
            return "dense"
        if script.endswith("run_subfit.py"):
            return "subfit"
        if script.endswith("run_baselines.py") and i + 1 < len(cmd):
            return cmd[i + 1]
    return "run"


def _print_command(cmd: List[str], dry_run: bool) -> None:
    if dry_run:
        tag = _paint("[DRY-RUN]", _CYAN, bold=True)
        _emit(f"{tag} {' '.join(cmd)}")
        return

    method = _method_from_cmd(cmd)
    model = _arg_value(cmd, "--model") or _arg_value(cmd, "--model_name") or "-"
    sparsity = _arg_value(cmd, "--sparsity-tag") or "-"
    output = _rel_display(_arg_value(cmd, "--results-csv"))
    mode = _arg_value(cmd, "--mode")
    method_label = method if mode is None else f"{method}/{mode}"
    tag = _paint("[RUN]", _CYAN, bold=True)
    _emit(f"\n{tag} {method_label} | model={model} | sparsity={sparsity} | output={output}")


def _requires_hf_token(model: str) -> bool:
    return model.startswith("meta-llama/")


def _check_hf_token(model: str, dry_run: bool) -> None:
    if dry_run:
        return
    if _requires_hf_token(model) and not os.getenv("HF_TOKEN"):
        raise SystemExit(f"[ERROR] {model} is gated and HF_TOKEN is missing. Set HF_TOKEN or ~/.hf_token.")


def _rounded_layer_count(model: str, sparsity: str, dry_run: bool) -> str:
    if dry_run:
        return "<auto_layers>"

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model, trust_remote_code=True, cache_dir=_cache_dir())
    n_layers = int(getattr(cfg, "num_hidden_layers"))
    count = int(round(n_layers * float(sparsity)))
    count = max(1, min(n_layers - 1, count))
    return str(count)


def _extend_common_args(cmd: List[str], result_csv: str, eval_seq_len: int) -> None:
    cmd.extend(
        [
            "--results-csv",
            _result_path(result_csv),
            "--eval-seq-len",
            str(eval_seq_len),
            "--cache-dir",
            _cache_dir(),
        ]
    )
    cmd.extend(_hf_token_args())


def _args_from_parameters(parameters: Dict[str, Any], *, hyphenate: bool = True) -> List[str]:
    args: List[str] = []
    for name, value in parameters.items():
        flag_name = name.replace("_", "-") if hyphenate else name
        flag = "--" + flag_name
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        if isinstance(value, list):
            for item in value:
                args.extend([flag, str(item)])
            continue
        args.extend([flag, str(value)])
    return args


def _replaceme_overrides_from_parameters(parameters: Dict[str, Any]) -> List[str]:
    args: List[str] = []
    for name, value in parameters.items():
        args.extend(["--config-override", f"{name}={json.dumps(value)}"])
    return args


def _commands_for_dense(config: Dict[str, Any], extra_args: List[str], dry_run: bool) -> List[List[str]]:
    eval_seq_len = int(config.get("eval_seq_len", 2048))
    result_csv = str(config["results_csv"])
    commands = []
    for model in config["models"]:
        _check_hf_token(model, dry_run)
        cmd = [_python_bin(), "scripts/run_dense.py", "--model", model, "--device", _device()]
        _extend_common_args(cmd, result_csv, eval_seq_len)
        cmd.extend(extra_args)
        commands.append(cmd)
    return commands


def _commands_for_subfit(
    config: Dict[str, Any], runs: List[Dict[str, Any]], extra_args: List[str], dry_run: bool
) -> List[List[str]]:
    commands = []
    for run in runs:
        eval_seq_len = int(run.get("eval_seq_len", config.get("eval_seq_len", 2048)))
        result_csv = str(run["results_csv"])
        fixed_args = _args_from_parameters(run.get("parameters", {}))
        fixed_args.extend(str(x) for x in run.get("args", []))
        for model in run.get("models", config["models"]):
            _check_hf_token(model, dry_run)
            for sparsity in run.get("sparsities", config["sparsities"]):
                blocks = _rounded_layer_count(model, str(sparsity), dry_run)
                cmd = [
                    _python_bin(),
                    "scripts/run_subfit.py",
                    "subfit",
                    "--model",
                    model,
                    "--sparsity-tag",
                    str(sparsity),
                    "--device",
                    _device(),
                    "--mlp-blocks-to-remove",
                    blocks,
                ]
                _extend_common_args(cmd, result_csv, eval_seq_len)
                cmd.extend(fixed_args)
                cmd.extend(extra_args)
                commands.append(cmd)
    return commands


def _commands_for_replaceme(
    config: Dict[str, Any], runs: List[Dict[str, Any]], extra_args: List[str], dry_run: bool
) -> List[List[str]]:
    commands = []
    for run in runs:
        eval_seq_len = int(run.get("eval_seq_len", config.get("eval_seq_len", 2048)))
        result_csv = str(run["results_csv"])
        model_configs = run["model_configs"]
        fixed_args = _replaceme_overrides_from_parameters(run.get("parameters", {}))
        for model in run.get("models", config["models"]):
            _check_hf_token(model, dry_run)
            config_path = model_configs[model]
            full_config_path = PROJECT_ROOT / config_path
            if not full_config_path.is_file():
                raise SystemExit(f"Missing ReplaceMe config: {config_path}")
            for sparsity in run.get("sparsities", config["sparsities"]):
                layers_to_skip = _rounded_layer_count(model, str(sparsity), dry_run)
                cmd = [
                    _python_bin(),
                    "scripts/run_baselines.py",
                    "replaceme",
                    "--config",
                    config_path,
                    "--model",
                    model,
                    "--layers-to-skip",
                    layers_to_skip,
                    "--sparsity-tag",
                    str(sparsity),
                ]
                _extend_common_args(cmd, result_csv, eval_seq_len)
                cmd.extend(fixed_args)
                cmd.extend(extra_args)
                commands.append(cmd)
    return commands


def _commands_for_streamline(
    config: Dict[str, Any], runs: List[Dict[str, Any]], extra_args: List[str], dry_run: bool
) -> List[List[str]]:
    commands = []
    for run in runs:
        eval_seq_len = int(run.get("eval_seq_len", config.get("eval_seq_len", 2048)))
        result_csv = str(run["results_csv"])
        mode = str(run.get("mode", "mseloss"))
        fixed_args = _args_from_parameters(run.get("parameters", {}), hyphenate=False)
        for model in run.get("models", config["models"]):
            _check_hf_token(model, dry_run)
            for sparsity in run.get("sparsities", config["sparsities"]):
                intervals = _rounded_layer_count(model, str(sparsity), dry_run)
                cmd = [
                    _python_bin(),
                    "scripts/run_baselines.py",
                    "streamline",
                    "--mode",
                    mode,
                    "--sparsity-tag",
                    str(sparsity),
                ]
                _extend_common_args(cmd, result_csv, eval_seq_len)
                cmd.extend(
                    [
                        "--",
                        "--model_name",
                        model,
                        "--cache_dir",
                        _cache_dir(),
                    ]
                )
                cmd.extend(fixed_args)
                cmd.extend(["--layer_intervals", intervals])
                cmd.extend(extra_args)
                commands.append(cmd)
    return commands


def _build_commands(
    config: Dict[str, Any], run_name: Optional[str], extra_args: List[str], dry_run: bool
) -> List[List[str]]:
    method = config["method"]
    runs = _selected_runs(config, run_name)
    if method == "dense":
        return _commands_for_dense(config, extra_args, dry_run)
    if method == "subfit":
        return _commands_for_subfit(config, runs, extra_args, dry_run)
    if method == "replaceme":
        return _commands_for_replaceme(config, runs, extra_args, dry_run)
    if method == "streamline":
        return _commands_for_streamline(config, runs, extra_args, dry_run)
    raise SystemExit(f"Unsupported method: {method}")


def main(argv: List[str]) -> None:
    config_path, run_name, dry_run, extra_args = _parse_args(argv)
    config = _load_config(config_path)
    _validate_config(config, config_path)
    commands = _build_commands(config, run_name, extra_args, dry_run)
    for cmd in commands:
        _print_command(cmd, dry_run)
        if not dry_run:
            subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main(sys.argv)
