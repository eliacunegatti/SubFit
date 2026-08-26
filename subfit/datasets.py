import os
import random
import sys
from tqdm import trange
from typing import Iterable, List, Optional

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers import PreTrainedTokenizerBase

_COLOR_ENABLED = sys.stdout.isatty() and os.getenv("NO_COLOR") is None
_RESET = "\033[0m"
_BOLD = "\033[1m"
_BLUE = "\033[34m"


def _paint(text: str, color: str = "", *, bold: bool = False) -> str:
    if not _COLOR_ENABLED:
        return text
    prefix = _BOLD if bold else ""
    prefix += color
    return f"{prefix}{text}{_RESET}"


def _eval_log(message: str) -> None:
    print(f"{_paint('[EVAL]', _BLUE, bold=True)} {message}", flush=True)


# We advise against using this data loading method as it introduces bias towards shorter sequences
def collect_samples_with_join(
    data_iter: Iterable, tokenizer: AutoTokenizer, num_samples: int, sequence_length: int, text_key: str = "text"
):
    data = []

    pbar = trange(num_samples, total=num_samples, desc="Preparing calibration data")
    samples_collected = 0
    current_sample = torch.tensor([], dtype=torch.int64)
    for sample in data_iter:
        tokenized_sample = tokenizer(sample[text_key], return_tensors="pt", add_special_tokens=False).input_ids
        current_sample = torch.cat([current_sample, tokenized_sample], dim=1)
        if current_sample.numel() >= sequence_length:
            samples_collected += 1
            pbar.update()
            data.append(current_sample[:, :sequence_length])  # trim to sequence length; this introduces bias
            current_sample = torch.tensor([], dtype=torch.int64)  # reset current sample
        else:
            # add 2 new lines to the current sample
            current_sample = torch.cat([current_sample, tokenizer("\n\n", return_tensors="pt", add_special_tokens=False).input_ids], dim=1) 
        # Stop if sufficient number of samples are collected
        if samples_collected >= num_samples:
            break
    return data


# Load and process WikiText2 dataset
def get_wikitext2(
    num_samples: int,
    sequence_length: int,
    tokenizer: AutoTokenizer,
    train: bool = True,
):
    _eval_log("Loading WikiText2")
    if train:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        train_tokens = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt", add_special_tokens=False).input_ids
        data = []
        for _ in trange(num_samples, total=num_samples, desc="Preparing calibration data"):
            i = random.randint(0, train_tokens.shape[1] - sequence_length - 1)
            data.append(train_tokens[:, i : i + sequence_length])
    else:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        test_tokens = tokenizer(
            "\n\n".join(dataset["text"]),
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids
        test_samples = test_tokens.numel() // sequence_length
        data = []
        for i in range(test_samples):
            data.append(test_tokens[:, i * sequence_length : (i + 1) * sequence_length])
    return data


# Load and process FineWeb-Edu v2 dataset
def get_fineweb_edu(
    num_tokens: int,
    sequence_length: int,
    tokenizer: AutoTokenizer,
    train: bool = True,
    dataset_size: Optional[int] = None,
):
    _eval_log("Loading FineWeb-Edu v2")
    # Important: non-streaming parquet loading can download large shards even for small selects.
    # For controlled small runs, use streaming and stop after `dataset_size` examples.
    if dataset_size is not None:
        dataset = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            split="train",
            streaming=True,
        )
        dataset = dataset.shuffle(seed=0, buffer_size=min(10_000, max(1, dataset_size)))
        dataset = dataset.take(dataset_size)
        _eval_log(f"FineWeb-Edu sample-10BT streaming | dataset_size={dataset_size}")
    else:
        dataset = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train")
        if train:
            dataset = dataset.select(range(dataset.num_rows // 2))
        else:
            dataset = dataset.select(range(dataset.num_rows // 2, dataset.num_rows))
        dataset = dataset.shuffle(seed=0)

    # Full eval mode: use all selected examples (e.g. full eval split)
    if not train and num_tokens <= 0:
        data = []
        for sample in dataset:
            tokenized_sample = tokenizer(
                sample["text"],
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids
            while tokenized_sample.shape[1] > sequence_length:
                data.append(tokenized_sample[:, :sequence_length])
                tokenized_sample = tokenized_sample[:, sequence_length:]
            if tokenized_sample.shape[1] > 0:
                data.append(tokenized_sample)
        _eval_log(f"Total tokens loaded={sum([sample.shape[1] for sample in data]):,}")
        return data

    target_windows = max(0, num_tokens // sequence_length)
    data_iter = iter(dataset)
    data = []
    while len(data) < target_windows:
        try:
            sample = next(data_iter)
        except StopIteration:
            break
        tokenized_sample = tokenizer(sample["text"], return_tensors="pt", add_special_tokens=False).input_ids
        # Calibration/training path: keep only full-length windows.
        for s in range(0, tokenized_sample.shape[1], sequence_length):
            chunk = tokenized_sample[:, s : s + sequence_length]
            if chunk.shape[1] == sequence_length:
                data.append(chunk)
                if len(data) >= target_windows:
                    break
    _eval_log(f"Total tokens loaded={sum([sample.shape[1] for sample in data]):,}")
    return data

# Load and process C4 dataset
def get_c4(
    num_samples: int,
    sequence_length: int,
    tokenizer: AutoTokenizer,
    train: bool = True,
):
    _eval_log("Loading C4")
    if train:
        dataset = load_dataset(
            "allenai/c4",
            "default",
            data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
            split="train",
            revision="607bd4c8450a42878aa9ddc051a65a055450ef87",  # pin revision
        )
        data = []
        data_iter = iter(dataset)
        data = collect_samples_with_join(data_iter, tokenizer, num_samples, sequence_length)
    else:
        dataset = load_dataset(
            "allenai/c4",
            "default",
            data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
            split="validation[:1100]",
            revision="607bd4c8450a42878aa9ddc051a65a055450ef87",  # pin revision
        )
        test_tokens = tokenizer(
            "\n\n".join(dataset["text"]),
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids
        test_samples = test_tokens.numel() // sequence_length
        data = []
        for i in range(test_samples):
            data.append(test_tokens[:, i * sequence_length : (i + 1) * sequence_length])
    return data




def _load_orca_dataset(
    num_tokens: int,
    sequence_length: int,
    tokenizer: PreTrainedTokenizerBase,
    train: bool = True  # unused, since only 'train' split exists
) -> List[torch.Tensor]:
    # how many full windows we need
    num_windows = num_tokens // sequence_length

    # 1) grab that many raw examples
    dd = load_dataset("Open-Orca/SlimOrca", split="train").select(range(num_windows))

    windows: List[torch.Tensor] = []
    for item in dd:
        # pick the human/assistant pair in the conversation
        # sometimes the first speaker is assistant, so we check:
        idx = 0 if item["conversations"][0]["from"] == "human" else 1
        dialog = [
            {"role": "user",      "content": item["conversations"][idx]["value"]},
            {"role": "assistant", "content": item["conversations"][idx + 1]["value"]},
        ]

        # 2) render as a single chat string
        text = tokenizer.apply_chat_template(dialog, tokenize=False)

        # 3) tokenize *without* truncation
        toks = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids

        # 4) slice into fixed-size windows
        #    (if a final window is too short, we drop it to keep consistency)
        for start in range(0, toks.size(1), sequence_length):
            chunk = toks[:, start : start + sequence_length]
            if chunk.size(1) == sequence_length:
                windows.append(chunk)

        # stop early once we have enough windows
        if len(windows) >= num_windows:
            break

    # trim any extra
    return windows[:num_windows]

def get_lambada_openai(
    sequence_length: int,
    tokenizer: AutoTokenizer,
) -> List[torch.Tensor]:
    """
    Restituisce il test-set di EleutherAI/lambada_openai spezzettato in finestre
    lunghe `sequence_length`.
    """
    _eval_log("Loading LAMBADA OpenAI test split")
    dataset = load_dataset("EleutherAI/lambada_openai", split="test")

    # Tokenizziamo tutto in un unico tensor per poi suddividerlo
    all_tokens = tokenizer(
        "\n\n".join(dataset["text"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids

    num_samples = all_tokens.numel() // sequence_length
    data = [
        all_tokens[:, i * sequence_length : (i + 1) * sequence_length]
        for i in range(num_samples)
    ]
    return data

def get_data(
    data_name_or_path: str,
    num_tokens: int,
    sequence_length: int,
    tokenizer: AutoTokenizer,
    train: bool = True,
    dataset_size: Optional[int] = None,
) -> List[torch.Tensor]:
    # For legacy reasons only fineweb_edu is loaded on a per token granularity
    if os.path.isfile(data_name_or_path):
        data = torch.load(data_name_or_path)[:num_tokens // sequence_length]  # load data
        data = [sample[:, :sequence_length] for sample in data]  # trim to sequence length
    elif data_name_or_path == "wikitext2":
        data = get_wikitext2(num_tokens // sequence_length, sequence_length, tokenizer, train) 
    elif data_name_or_path == "c4":
        data = get_c4(num_tokens // sequence_length, sequence_length, tokenizer, train)
    elif data_name_or_path == "fineweb_edu":
        data = get_fineweb_edu(
            num_tokens,
            sequence_length,
            tokenizer,
            train,
            dataset_size=dataset_size,
        )
    elif data_name_or_path == "orca":
        # delegate to your custom loader:
        data = _load_orca_dataset(num_tokens, sequence_length, tokenizer, train=train)
    elif data_name_or_path in {"lambada_openai", "lambada"}:
        if train:
            raise ValueError("EleutherAI/lambada_openai contiene solo il test-set; usa train=False")
        data = get_lambada_openai(sequence_length, tokenizer)
    else:
        raise ValueError(f"Unknown dataset: {data_name_or_path}")

    return data
