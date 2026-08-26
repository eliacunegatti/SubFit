import os
import sys
import logging
import torch
from tqdm import trange
import torch.nn.functional as F


TASK_PRIMARY_METRICS = {
    "hellaswag": ["acc_norm,none", "acc,none", "acc_norm", "acc"],
    "piqa": ["acc_norm,none", "acc,none", "acc_norm", "acc"],
    "winogrande": ["acc,none", "acc"],
    "openbookqa": ["acc_norm,none", "acc,none", "acc_norm", "acc"],
    "social_iqa": ["acc,none", "acc"],
    "boolq": ["acc,none", "acc"],
    "truthfulqa_mc1": ["mc1,none", "mc1"],
    "mmlu": ["acc,none", "acc"],

    "arc_challenge": ["acc_norm,none", "acc,none", "acc_norm", "acc"],
    "arc_easy": ["acc_norm,none", "acc,none", "acc_norm", "acc"],

    "mathqa": ["acc_norm,none", "acc,none", "acc_norm", "acc"],
    "sciq": ["acc_norm,none", "acc,none", "acc_norm", "acc"],

#GSM8K is reported in the paper as case where compression at high sparsity levels fails
#    "gsm8k": [ 
#        "exact_match,flexible-extract",
#        "exact_match,strict-match",
#        "exact_match,none",
#        "exact_match",
#    ],


}
_COLOR_ENABLED = sys.stdout.isatty() and os.getenv("NO_COLOR") is None


def _is_numeric_metric(value):
  return isinstance(value, (int, float)) and not isinstance(value, bool)


def _select_primary_metric(task_res, task_name=None):
  # Prefer canonical score keys; avoid counts/stderr bookkeeping.
  task_name = str(task_name or "").lower()
  priority = list(TASK_PRIMARY_METRICS.get(task_name, []))
  if not priority:
    priority = [
      "acc,none",
      "acc_norm,none",
      "acc",
      "exact_match,strict-match",
      "exact_match,flexible-extract",
      "exact_match,none",
      "exact_match",
      "f1,none",
      "f1",
      "mc1",
      "mc2",
    ]
  for key in priority:
    val = task_res.get(key, None)
    if _is_numeric_metric(val):
      return key, float(val)

  allowed_prefixes = ("acc", "exact_match", "f1", "mc1", "mc2")
  forbidden_tokens = (
    "stderr",
    "std",
    "var",
    "sample",
    "count",
    "num_",
    "n_",
    "bytes",
    "tokens",
  )
  for key, val in task_res.items():
    key_l = str(key).lower()
    if not _is_numeric_metric(val):
      continue
    if any(tok in key_l for tok in forbidden_tokens):
      continue
    if key_l.startswith(allowed_prefixes):
      return key, float(val)
  return None, None


def _build_model_args_string(**kwargs):
  # lm-eval expects a comma-separated key=value string.
  parts = []
  for key, value in kwargs.items():
    if value is None or value == "":
      continue
    if isinstance(value, bool):
      val_str = "True" if value else "False"
    else:
      val_str = str(value)
    parts.append(f"{key}={val_str}")
  return ",".join(parts)


def _is_deepseek_model_name(model_name: str) -> bool:
  return "deepseek" in str(model_name or "").lower()


# The following code was sourced and adapted from the repository:
# https://github.com/IST-DASLab/EvoPress
@torch.no_grad()
def compute_perplexity(model, data, batch_size: int = 1):
    num_samples = len(data)
    device = next(model.parameters()).device
    # Running estimate of negative log-likelihood
    nll_running = torch.tensor(0.0, device=device)
    # Number of tokens processed to far
    tokens_processed = 0
    skipped_short = 0
    skipped_non_finite = 0
    # Loop through each batch
    for i in trange(
        0,
        num_samples,
        batch_size,
        desc="[EVAL] perplexity",
        leave=False,
        colour="blue" if _COLOR_ENABLED else None,
        dynamic_ncols=True,
    ):
        j = min(i + batch_size, num_samples)
        inputs = torch.cat(data[i:j]).to(device)
        if inputs.size(1) < 2:
            skipped_short += 1
            continue
        # Forward pass through the model
        lm_logits = model(inputs).logits
        # Shift logits and labels for next token prediction
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]
        batch_tokens = shift_labels.numel()
        if batch_tokens == 0:
            skipped_short += 1
            continue
        # Compute loss
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))
        if not torch.isfinite(loss):
            skipped_non_finite += 1
            continue
        # Calculate negative log likelihood
        denom = tokens_processed + batch_tokens
        if denom == 0:
            continue
        a = batch_tokens / denom
        b = tokens_processed / denom
        nll_running = a * loss + b * nll_running
        # Update number of processed tokens
        tokens_processed += batch_tokens

    if tokens_processed == 0:
        raise RuntimeError(
            "No valid tokens available for perplexity computation. "
            "Check eval dataset chunking/sequence lengths."
        )

    if skipped_short or skipped_non_finite:
        logging.info(
            "[EVAL] PPL skipped batches | short=%d | non_finite=%d",
            skipped_short,
            skipped_non_finite,
        )
    # Compute perplexity
    ppl = nll_running.exp().item()
    return ppl


# Downstream tasks evaluation with Lm Eval Harness
def evaluation_downstream(model, model_name, num_fewshot=0):
  # Hardcoded task list to avoid passing long CLI arguments.
  # Per-task fewshot: set Winogrande=5-shot, others 0-shot.
  task_list = {
    # Commonsense
    "hellaswag": 0,
    "piqa": 0,
    "winogrande": 5,
    "openbookqa": 0,
    "social_iqa": 0,
    # Knowledge 
    "mmlu": 5,
    #QA
    "boolq": 0,
    "truthfulqa_mc1": 0,
    # Reasoning
    "arc_challenge": 0,
    "arc_easy": 0,

    # Math
    #"gsm8k": 5,
    "mathqa": 0,

    #Science
    "sciq": 0,
  }
  results = eval_zero_shot(
    model_name,
    model,
    task_list,
    num_fewshot=num_fewshot,
    use_accelerate=True,
    access_token=os.getenv("HF_TOKEN"),
  )

  logging.info("[EVAL] Downstream task metrics")
  metrics = {}
  for task in results["results"].keys():
    task_res = results["results"][task]
    alias = task_res.get("alias", task)
    metric_key, metric_val = _select_primary_metric(task_res, task_name=task)
    if metric_key is None:
      logging.info("[EVAL] %-18s no numeric metric found", alias)
    else:
      logging.info("[EVAL] %-18s %s=%.6f", alias, metric_key, metric_val)
      # Log the alternate accuracy metric too when present, so comparisons stay explicit.
      alt_candidates = [k for k in ("acc,none", "acc_norm,none") if k != metric_key]
      for alt_key in alt_candidates:
        alt_val = task_res.get(alt_key, None)
        if _is_numeric_metric(alt_val):
          logging.info("[EVAL] %-18s %s=%.6f [secondary]", alias, alt_key, float(alt_val))
      metrics[str(task)] = float(metric_val)
  return metrics


# The following code was sourced and adapted from the repository:
# https://github.com/eliacunegatti/NeuroAL
def eval_zero_shot(
  model_name,
  model,
  task_list=["arc_challenge", "arc_easy", "hellaswag", "piqa", "winogrande"],
  num_fewshot=0,
  use_accelerate=False,
  access_token=None,
  limit=None,
):
  # Lazy import: lm_eval pulls many heavy deps (scipy/sklearn/etc.).
  # Import only when downstream evaluation is explicitly requested.
  import lm_eval
  try:
    from lm_eval import evaluator as lmeval_evaluator
  except Exception:
    import lm_eval.evaluator as lmeval_evaluator

  hf_token = access_token if access_token else os.getenv("HF_TOKEN")
  if limit is None and ("70b" in model_name or "65b" in model_name):
    limit = 2000

  # Filter out tasks not present in the installed lm_eval version.
  available = set()
  try:
    from lm_eval.tasks import TaskManager
    tm = TaskManager()
    available = set(tm.all_tasks)
  except Exception:
    try:
      available = set(lm_eval.tasks.TASK_REGISTRY.keys())
    except Exception:
      available = set()
  if available:
    if isinstance(task_list, dict):
      requested = []
      for t in task_list.keys():
        if t not in requested:
          requested.append(t)
      missing = [t for t in requested if t not in available]
      if missing:
        logging.info("Skipping unavailable tasks: %s", missing)
      task_list = {t: task_list[t] for t in requested if t in available}
    else:
      requested = []
      for t in task_list:
        if t not in requested:
          requested.append(t)
      missing = [t for t in requested if t not in available]
      if missing:
        logging.info("Skipping unavailable tasks: %s", missing)
      task_list = [t for t in requested if t in available]

  # Always evaluate the in-memory model object when provided, so downstream
  # uses the exact pruned model passed by caller without save/load overhead.
  use_hf_backend = isinstance(model, str)
  model_args = None
  if use_hf_backend:
    model_batch_size = os.getenv("LM_EVAL_MODEL_BATCH_SIZE")
    model_args = _build_model_args_string(
      pretrained=model,
      use_accelerate=bool(use_accelerate),
      token=hf_token,
      batch_size=model_batch_size,
    )
    lm_eval_model = "hf"
  else:
    try:
      from lm_eval.models.huggingface import HFLM
    except Exception:
      from lm_eval.models import huggingface as _hf
      HFLM = _hf.HFLM
    lm_eval_model = HFLM(pretrained=model)

  eval_seed = int(os.getenv("LM_EVAL_SEED", "42"))
  is_deepseek = _is_deepseek_model_name(model_name)
  if is_deepseek:
    logging.info("DeepSeek model detected: enabling per-task chat-template fallback on assertion errors.")

  if isinstance(task_list, dict):
    logging.info("Testing tasks (per-task fewshot): %s", task_list)
    results = {"results": {}}
    for task, fewshot in task_list.items():
      # GSM8K extraction is sensitive to formatting; chat templates can
      # wrap prompts/answers and break numeric answer parsing.
      use_chat_template = str(task).lower() != "gsm8k"
      eval_kwargs = dict(
        model=lm_eval_model,
        tasks=[task],
        num_fewshot=fewshot,
        batch_size=None,
        device=None,
        limit=limit,
        check_integrity=False,
        apply_chat_template=use_chat_template,
        system_instruction=None,
        random_seed=eval_seed,
        numpy_random_seed=eval_seed,
        torch_random_seed=eval_seed,
        fewshot_random_seed=eval_seed,
      )
      if model_args is not None:
        eval_kwargs["model_args"] = model_args
      try:
        res = lmeval_evaluator.simple_evaluate(**eval_kwargs)
      except AssertionError:
        if is_deepseek and use_chat_template:
          logging.warning(
            "Task %s failed with chat template assertion; retrying without chat template.",
            task,
          )
          eval_kwargs["apply_chat_template"] = False
          eval_kwargs["system_instruction"] = None
          res = lmeval_evaluator.simple_evaluate(**eval_kwargs)
        else:
          raise
      results["results"].update(res.get("results", {}))
  else:
    logging.info("Testing tasks: %s", task_list)
    if is_deepseek:
      results = {"results": {}}
      for task in task_list:
        use_chat_template = str(task).lower() != "gsm8k"
        eval_kwargs = dict(
          model=lm_eval_model,
          tasks=[task],
          num_fewshot=num_fewshot,
          batch_size=None,
          device=None,
          limit=limit,
          check_integrity=False,
          apply_chat_template=use_chat_template,
          system_instruction=None,
          random_seed=eval_seed,
          numpy_random_seed=eval_seed,
          torch_random_seed=eval_seed,
          fewshot_random_seed=eval_seed,
        )
        if model_args is not None:
          eval_kwargs["model_args"] = model_args
        try:
          res = lmeval_evaluator.simple_evaluate(**eval_kwargs)
        except AssertionError:
          if use_chat_template:
            logging.warning(
              "Task %s failed with chat template assertion; retrying without chat template.",
              task,
            )
            eval_kwargs["apply_chat_template"] = False
            eval_kwargs["system_instruction"] = None
            res = lmeval_evaluator.simple_evaluate(**eval_kwargs)
          else:
            raise
        results["results"].update(res.get("results", {}))
    else:
      eval_kwargs = dict(
        model=lm_eval_model,
        tasks=task_list,
        num_fewshot=num_fewshot,
        batch_size=None,
        device=None,
        limit=limit,
        check_integrity=False,
        apply_chat_template=True,
        system_instruction=None,
        random_seed=eval_seed,
        numpy_random_seed=eval_seed,
        torch_random_seed=eval_seed,
        fewshot_random_seed=eval_seed,
      )
      if model_args is not None:
        eval_kwargs["model_args"] = model_args
      results = lmeval_evaluator.simple_evaluate(**eval_kwargs)

  return results
