# SubFit Configuration

SubFit experiments are configured through:

```text
experiments/config/subfit/base.json
experiments/config/subfit/instruct.json
```

The two files define the models, sparsity levels, output paths, and SubFit hyperparameters used by the public release scripts.

Since JSON does not support inline comments, this page provides a concise reference for the exposed configuration options.

## Experiment Settings

| Field | Description |
| --- | --- |
| `method` | Experiment method. Must be `subfit`. |
| `split` | Model split: `base` or `instruct`. |
| `models` | Hugging Face model identifiers included in the experiment. |
| `sparsities` | Target compression levels. |
| `runs` | Named experiment configurations executed by `scripts/run_experiment.py`. |

Each entry in `runs` may define:

| Field | Description |
| --- | --- |
| `name` | Run identifier used with `--run <name>`. |
| `results_csv` | Output CSV file. Relative paths are resolved under `outdir/` unless `RESULTS_DIR` is set. |
| `eval_seq_len` | Sequence length used during evaluation. |
| `parameters` | SubFit-specific hyperparameters passed to `run_subfit.py`. |

## SubFit Parameters

### Attention Selection and Replacement

| Parameter | Description |
| --- | --- |
| `pass0_attn_score_kind` | Criterion used to rank Attention submodules. The release pipeline uses `impact`. |
| `pass0_attn_samples` | Number of calibration windows used for Attention scoring. |
| `attn_repl_rank` | Rank of the low-rank Attention residual bypass. |
| `attn_repl_ridge` | Ridge regularization used when fitting the Attention residual bypass. |

### FeedForward Selection and Replacement

| Parameter | Description |
| --- | --- |
| `pass1_score_kind` | Criterion used to rank FeedForward submodules. The release uses `shared_impact_fit` for base models and `cosine` for instruction-tuned models. |
| `pass1_score_samples` | Number of calibration windows used for FeedForward scoring. |
| `mlp_repl_rank` | Rank of the low-rank FeedForward residual bypass. |
| `mlp_repl_ridge` | Ridge regularization used when fitting the FeedForward residual bypass. |

### Calibration

| Parameter | Description |
| --- | --- |
| `calib_seq_len` | Length of calibration windows. Larger values expose SubFit to longer contexts but increase runtime and GPU memory usage. |
| `calib_total_samples` | Total number of calibration windows used for scoring and fitting. |
| `window_selection_mode` | Strategy used to sample calibration windows from tokenized examples. |
| `seed` | Random seed used for calibration sampling and selection. |

### Instruction-Tuned Calibration

These parameters are only used for instruction-tuned models.

| Parameter | Description |
| --- | --- |
| `assistant_weight` | Weight assigned to assistant-response tokens during calibration. |
| `non_assistant_weight` | Weight assigned to non-assistant tokens during calibration. |
| `instruct_full_seq_windowing` | Preserves complete instruction-formatted sequences when constructing calibration windows. |
