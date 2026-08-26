import os
from dataclasses import dataclass, field
from transformers import TrainingArguments as DefaultTrainingArguments
from typing import Optional


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """

    model_name: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"},
        default="meta-llama/Llama-3.1-8B"
    )

    cache_dir: Optional[str] = field(
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "llm_weights")),
        metadata={"help": "Cache directory for Hugging Face models/datasets"},
    )
    
    use_fast: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    

@dataclass
class TrainingArguments(DefaultTrainingArguments):

    output_dir: Optional[str] = field(
        default="./pruned_model",
    )

    layer_intervals: Optional[int] = field(default=8)

    lightweight_kind: Optional[str] = field(
        default="decoder_layer_copy",
        metadata={
            "help": (
                "Lightweight network kind for Streamline MSE path. "
                "Use 'decoder_layer_copy' (default, block-level) or 'ffn' (MLP-only)."
            )
        },
    )
    
    cosine_num_data: Optional[int] = field(default=50)
    train_num_data: Optional[int] = field(default=100000)

    quick_num_data: Optional[int] = field(
        default=None,
        metadata={"help": "If set, use a fast path: take only the first N samples and skip dataset filtering."},
    )

    raw_first_n: bool = field(
        default=True,
        metadata={"help": "If true, always use the first train_num_data samples (ReplaceMe-style) and skip filtering."},
    )
    
    batch_size: Optional[int] = field(default=8)
    
    gradient_accumulation_step: Optional[int] = field(default=16)
    
    epoches: Optional[int] = field(default=1)
    
    lr: float = field(default=2e-4)
    wd: float = field(default=1e-3)

    min_lr: float = field(default=5e-5)


    

    
    

    
    
