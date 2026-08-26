<div align="center">

<h3>
  EMNLP 2026 Findings
  <br>
  ────────────
</h3>

<h2>
  From Layers to Submodules: Rethinking Granularity in Replacement-Based LLM Compression
</h2>

[Elia Cunegatti](https://eliacunegatti.github.io/), [Marcus Vukojevic](https://www.linkedin.com/in/marcus-vukojevic/), [Erik Nielsen](https://www.linkedin.com/in/erik-nielsen-5b317a234/), [Giovanni Iacca](https://sites.google.com/site/giovanniiacca/) <br>

[![Paper](https://img.shields.io/badge/Paper-EMNLP%202026%20Findings-blue)]()
[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2606.02559)
[![License](https://img.shields.io/badge/License-See%20LICENSE-lightgrey)](LICENSE)

</div>


> **Abstract.** *Post-training compression of Large Language Models (LLMs) removes entire architectural components, either deleting them or replacing them with fitted modules. Existing replacement-based methods share two design constraints: full-layer granularity and contiguous selection. We argue that this is overly restrictive: redundancy in pretrained transformers is not confined to contiguous regions, nor does it evenly distribute between Attention and FeedForward outputs, implying that different strategies best approximate different submodule types and that removable components need not cluster within contiguous depth ranges.
Based on this intuition, we introduce **SubFit** (**Submodule-Level Fitted Compression**), which compresses LLMs at the submodule level: Attention and FeedForward submodules are selected non-contiguously, and each receives its own lightweight fitted residual bypass. SubFit operates post-training and requires only calibration data. Across ten LLMs, five base and five instruction-tuned, five sparsity levels from 12.5% to 37.5%, and four replacement-based baselines, SubFit achieves the best aggregate perplexity-accuracy trade-off across the evaluated sparsity levels, with larger gains under aggressive compression. At 25% sparsity, it retains 84.6% of dense downstream accuracy and incurs 2.42x perplexity degradation, against 81.6% and 4.34x for the strongest baselines, while delivering measurable inference speedup and KV-cache savings.*


<p align="center">
  <img src="docs/teaser_tradeoff.png" alt="" width="500"/>
  <br>
  <em></em>
</p>


## Citation
⭐ If you found this repository useful, please consider giving it a star and citing our paper: 

```bibtex
@article{cunegatti2026layers,
  title={From layers to submodules: Rethinking granularity in replacement-based llm compression},
  author={Cunegatti, Elia and Vukojevic, Marcus and Nielsen, Erik and Iacca, Giovanni},
  journal={arXiv preprint arXiv:2606.02559},
  year={2026}
}
```

## Overview

SubFit is a post-training compression method for LLMs. Given calibration data, it:

1. scores Attention submodules and selects removable ones non-contiguously;
2. fits lightweight diagonal low-rank residual bypasses for selected Attention modules;
3. scores FeedForward submodules independently;
4. fits shared-basis diagonal low-rank residual bypasses for selected FeedForward modules;
5. evaluates compressed models with perplexity for base models and downstream tasks for instruction-tuned models.

This release contains the final SubFit pipeline, dense evaluation, and wrappers for the external ReplaceMe and LLM-Streamline baselines.

## Features

- ✅ Post-training compression (no retraining required)
- ✅ Non-contiguous submodule selection
- ✅ Independent compression of Attention and FeedForward submodules
- ✅ Compression replacement via Lightweight fitted residual bypasses
- ✅ Supports both base and instruction-tuned LLMs
- ✅ Includes ReplaceMe and LLM-Streamline baselines

## Repository Structure

```text
subfit/
  datasets.py              # calibration and perplexity dataset loaders
  distill.py               # SubFit scoring, fitting, masking, and replacement
  evaluation.py            # perplexity and lm-eval downstream evaluation
  mix_calib.py             # SlimPajama / SlimOrca calibration construction
  utilities.py             # model loading and masking utilities

baselines/
  ReplaceMe-main/          # external ReplaceMe baseline
  LLM-Streamline-main/     # external LLM-Streamline baseline

scripts/
  run_subfit.py            # direct SubFit launcher
  run_dense.py             # dense model evaluator
  run_baselines.py         # ReplaceMe and Streamline launcher
  run_experiment.py        # JSON config runner used by bash scripts

experiments/
  config/                  # model lists, sparsities, and method parameters
  run/                     # public bash entry points

docs/
  subfit_config.md         # SubFit config parameter reference
```

## Installation

The code was tested with Python 3.11. Create the provided conda environment:

```bash
conda env create -f environment.yml
conda activate fusion
```

Instruction-tuned model evaluation uses `lm-evaluation-harness`. Install it in the same environment:

```bash
git clone https://github.com/EleutherAI/lm-evaluation-harness
cd lm-evaluation-harness
pip install -e .
cd ..
```

The experiments use Hugging Face models and datasets. Set a Hugging Face token when running gated models such as Llama:

```bash
export HF_TOKEN=<your_huggingface_token>
```

By default, models and datasets are cached under `llm_weights/`. You can override the cache and output locations:

```bash
export CACHE_DIR=/path/to/cache
export RESULTS_DIR=/path/to/results
```

## Quick Start (≈5 min)

Run a small SubFit smoke test on Llama 3.2 1B base:

```bash
python scripts/run_subfit.py subfit --model meta-llama/Llama-3.2-1B --sparsity 0.125 --calib-total-samples 500
```

Run the same smoke test on Llama 3.2 1B Instruct:

```bash
python scripts/run_subfit.py subfit --model meta-llama/Llama-3.2-1B-Instruct --sparsity 0.125 --calib-total-samples 500
```

These direct commands only require a model id and a target sparsity. All other SubFit parameters use the CLI defaults. Results are appended to:

```text
outdir/subfit_smoke_results.csv
```

## Looking to reproduce the paper?


Use the scripts under ```experiments/run/```, which reproduce all experiments reported in the paper.

| Method | Run | Configuration |
| --- | --- | --- |
| **SubFit** | `bash experiments/run/subfit_base.sh`<br>`bash experiments/run/subfit_instruct.sh` | `experiments/config/subfit/` |
| **Dense Models** | `bash experiments/run/dense/dense_base.sh`<br>`bash experiments/run/dense/dense_instruct.sh` | `experiments/config/dense/` |
| **ReplaceMe** | `bash experiments/run/baselines/replaceme_base_lstq.sh`<br>`bash experiments/run/baselines/replaceme_base_cosine.sh`<br>`bash experiments/run/baselines/replaceme_instruct_lstq.sh`<br>`bash experiments/run/baselines/replaceme_instruct_cosine.sh` | `experiments/config/replaceme/` |
| **LLM-Streamline** | `bash experiments/run/baselines/streamline_base_layer.sh`<br>`bash experiments/run/baselines/streamline_base_ffn.sh`<br>`bash experiments/run/baselines/streamline_instruct_layer.sh`<br>`bash experiments/run/baselines/streamline_instruct_ffn.sh` | `experiments/config/streamline/` |

## Dry Runs

Every public wrapper supports `--dry-run`, which prints the commands without loading models or datasets:

```bash
bash experiments/run/subfit_base.sh --dry-run
bash experiments/run/dense/dense_base.sh --dry-run
bash experiments/run/baselines/replaceme.sh --dry-run
bash experiments/run/baselines/streamline.sh --dry-run
```

This is the recommended first check after installation.

## Configuration

The public configs define:

- model ids;
- sparsity levels: `0.125`, `0.20`, `0.25`, `0.30`, `0.375`;
- output CSV names;
- method-specific parameters.

SubFit keeps the final replacement modes fixed:

```text
Attention replacement = diag_lowrank
MLP replacement       = diag_lowrank_shared
```

The exposed SubFit scoring choices are:

```text
pass0_attn_score_kind = impact
pass1_score_kind     = shared_impact_fit or cosine
```

## Evaluation

**Base Models (Perplexity)**

- LAMBADA OpenAI
- C4
- WikiText2

**Instruction-Tuned Models (`lm-evaluation-harness`)**

- **Commonsense:** HellaSwag, PIQA, Winogrande, OpenBookQA, Social IQA
- **Knowledge:** MMLU
- **Question Answering:** BoolQ, TruthfulQA MC1
- **Reasoning:** ARC-Easy, ARC-Challenge
- **Mathematics:** MathQA, GSM8K *(reported separately as a high-sparsity failure case)*
- **Science:** SciQ

## Outputs

Experiment outputs are written under `outdir/` by default. Typical CSV files are:

```text
outdir/dense_base_results.csv
outdir/dense_instruct_results.csv
outdir/subfit_base_results.csv
outdir/subfit_instruct_results.csv
outdir/replaceme_lstsq_base_results.csv
outdir/replaceme_cosine_base_results.csv
outdir/replaceme_lstsq_instruct_results.csv
outdir/replaceme_cosine_instruct_results.csv
outdir/streamline_block_base_results.csv
outdir/streamline_ffn_base_results.csv
outdir/streamline_block_instruct_results.csv
outdir/streamline_ffn_instruct_results.csv
```

Large model caches, temporary compressed models, logs, and generated outputs should not be committed.

## Reproducibility Notes

The release scripts set cache locations consistently and pass all method parameters through JSON configs. For gated Hugging Face models, either export `HF_TOKEN` or place the token in `~/.hf_token`; the scripts read it without printing it in command logs.

The JSON runner resolves relative result paths under `outdir/` unless `RESULTS_DIR` is set. Relative model caches resolve under `llm_weights/` unless `CACHE_DIR` is set.


## 💡 Practical Tips 💡

🛡️ **Need better compression quality?**<br>If you want stronger compression quality, increase `calib_seq_len`: SubFit sees longer contexts during calibration, but the run takes longer and needs more GPU memory. 

⚡️ **Need a faster execution runtime?**<br>If you want a faster sanity check, decrease `calib_total_samples`: in practice it usually speeds things up a lot, while the performance metrics tend not to change a lot.




## Acknowledgements

This repository includes the original codebase of the main baselines:

- [ReplaceMe](https://github.com/mts-ai/replaceme)
- [LLM-Streamline](https://github.com/RUCKBReasoning/LLM-Streamline)


## Contact

For questions, please open an issue or contact me directly at:

```text
elia.cunegatti@unitn.it
```
