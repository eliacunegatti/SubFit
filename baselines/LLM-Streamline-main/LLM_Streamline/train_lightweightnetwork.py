import torch
import copy
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, concatenate_datasets, load_from_disk
from tqdm import tqdm
from itertools import chain
import gc
from transformers import DataCollatorForLanguageModeling

from transformers.models.opt.modeling_opt import OPTDecoderLayer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from LLM_Streamline.scheduler import get_cosine_schedule_with_warmup
from LLM_Streamline.get_cosine import get_cosine_similarity

class CustomDataset(Dataset):
    def __init__(self, input_data, output_data):
        self.input_data = input_data
        self.output_data = output_data
    
    def __getitem__(self,index):
        return self.input_data[index].clone().detach(), self.output_data[index].clone().detach()

    def __len__(self):
        return len(self.input_data)


class FFNOnlyWrapper(nn.Module):
    """Decoder-layer compatible FFN-only replacement used for Streamline FFN mode."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.mlp = copy.deepcopy(layer.mlp)
        # Preserve lightweight metadata some HF model loops inspect on decoder
        # layers before calling forward (e.g. Qwen2/Qwen3 attention_type).
        for attr in ("attention_type", "layer_idx", "sliding_window"):
            if hasattr(layer, attr):
                setattr(self, attr, getattr(layer, attr))
        # Mirror all simple non-module attributes from the source layer so model
        # loops that branch on layer metadata keep working across families.
        for key, value in layer.__dict__.items():
            if key.startswith("_") or hasattr(self, key):
                continue
            if key in layer._modules or key in layer._parameters or key in layer._buffers:
                continue
            if isinstance(value, (nn.Module, nn.Parameter, torch.Tensor)):
                continue
            setattr(self, key, copy.deepcopy(value))
        norm = None
        for attr in (
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "ffn_norm",
        ):
            candidate = getattr(layer, attr, None)
            if candidate is not None:
                norm = copy.deepcopy(candidate)
                break
        self.ffn_norm = norm

    def forward(self, hidden_states=None, *args, **kwargs):
        if hidden_states is None:
            if args:
                hidden_states = args[0]
            else:
                raise ValueError("FFNOnlyWrapper.forward requires hidden_states")
        residual = hidden_states
        if self.ffn_norm is not None:
            hidden_states = self.ffn_norm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        outputs = (hidden_states,)
        if bool(kwargs.get("output_attentions", False)):
            outputs += (None,)
        if bool(kwargs.get("use_cache", False)) or (kwargs.get("past_key_value", None) is not None):
            outputs += (kwargs.get("past_key_value", None),)
        return outputs


def _forward_layer(layer, hidden_states, position_ids, rotary_emb=None):
    """
    Helper to run a single decoder layer across HF versions.
    Newer Llama layers require rotary position_embeddings (cos, sin).
    """
    attn = getattr(layer, "self_attn", None)
    if rotary_emb is not None:
        cos, sin = rotary_emb(hidden_states, position_ids)
        return layer(hidden_states=hidden_states, position_ids=position_ids, position_embeddings=(cos, sin))
    if attn is not None and hasattr(attn, "rotary_emb"):
        cos, sin = attn.rotary_emb(hidden_states, position_ids)
        return layer(hidden_states=hidden_states, position_ids=position_ids, position_embeddings=(cos, sin))
    if hasattr(layer, "rotary_emb"):
        cos, sin = layer.rotary_emb(hidden_states, position_ids)
        return layer(hidden_states=hidden_states, position_ids=position_ids, position_embeddings=(cos, sin))
    if attn is not None and hasattr(attn, "rotary_emb_dim"):
        try:
            cos, sin = attn.rotary_emb(hidden_states, position_ids)
            return layer(hidden_states=hidden_states, position_ids=position_ids, position_embeddings=(cos, sin))
        except Exception:
            pass
    return layer(hidden_states=hidden_states, position_ids=position_ids)


@torch.no_grad()
def _forward_backbone_hidden_states(model, input_ids, attention_mask):
    try:
        teacher_device = next(model.parameters()).device
    except StopIteration:
        teacher_device = input_ids.device
    if input_ids.device != teacher_device:
        input_ids = input_ids.to(teacher_device)
    if attention_mask.device != teacher_device:
        attention_mask = attention_mask.to(teacher_device)
    kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )
    if hasattr(model, "model"):
        return model.model(**kwargs).hidden_states
    if hasattr(model, "transformer"):
        return model.transformer(**kwargs).hidden_states
    return model(**kwargs).hidden_states


def _is_instruct_model_name(model_name: str) -> bool:
    lower = str(model_name or "").lower()
    base = lower.split("/")[-1]
    return ("instruct" in lower) or ("chat" in lower) or base.endswith("-it") or base.endswith("_it")

def _is_llama_family_name(model_name: str) -> bool:
    lower = str(model_name or "").lower()
    return any(tag in lower for tag in ("llama", "mistral", "qwen", "gemma", "deepseek"))


def _load_streamline_training_dataset(model_name: str, tokenizer, cache_dir=None):
    # Align instruct preprocessing with ReplaceMe:
    # Open-Orca/SlimOrca + chat-template rendering.
    if _is_instruct_model_name(model_name):
        dataset = load_dataset("Open-Orca/SlimOrca", cache_dir=cache_dir)["train"]

        def _to_chat_text(example):
            conversations = example.get("conversations")
            if not conversations or len(conversations) < 2:
                return {"text": ""}
            idx = 0 if conversations[0].get("from") == "human" else 1
            if idx + 1 >= len(conversations):
                return {"text": ""}
            user_turn = conversations[idx]
            assistant_turn = conversations[idx + 1]
            user_content = user_turn.get("value") or user_turn.get("content") or ""
            assistant_content = assistant_turn.get("value") or assistant_turn.get("content") or ""
            if not user_content or not assistant_content:
                return {"text": ""}
            dialog = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ]
            try:
                text = tokenizer.apply_chat_template(dialog, tokenize=False)
            except Exception:
                text = f"user: {user_content}\nassistant: {assistant_content}"
            return {"text": text}

        dataset = dataset.map(
            _to_chat_text,
            remove_columns=dataset.column_names,
            desc="Formatting SlimOrca with chat template",
        )
        dataset = dataset.filter(lambda ex: bool(ex.get("text", "")))
        return dataset

    return load_dataset("DKYoon/SlimPajama-6B", cache_dir=cache_dir)["train"]

def process_datasets(dataset, train_num_data, tokenizer, quick_num_data=None, raw_first_n: bool = False):
    '''
    We divided the proportions of RedPajamaCommonCrawl, RedPajamaArXiv, 
    and RedPajamaBook by a normalization value because the data length 
    in these domains is higher than in other domains.
    '''
    has_meta = "meta" in dataset.column_names
    if quick_num_data is not None or raw_first_n or not has_meta:
        # Non-RedPajama datasets (e.g., SlimOrca) do not expose `meta`;
        # use first-N split to keep behavior deterministic.
        n = int(quick_num_data) if quick_num_data is not None else int(train_num_data)
        n = min(len(dataset), n)
        dataset = dataset.select(range(n))
        split = dataset.train_test_split(test_size=0.1, seed=42)
        dataset, test_dataset = split["train"], split["test"]
    else:
        proportions = {
        "RedPajamaC4": 0.492,
        "RedPajamaStackExchange": 0.01,
        "RedPajamaCommonCrawl": 0.361 / 3,
        "RedPajamaGithub": 0.008,
        "RedPajamaWikipedia": 0.031,
        "RedPajamaArXiv": 0.007 / 20,
        "RedPajamaBook": 0.091 / 200
        }
        
        filtered_datasets = {
            name: dataset.filter(lambda x: x['meta'] == {"redpajama_set_name": f"{name}"})
            for name in proportions.keys()
        }
        
        test_datasets = []
        train_datasets = []

        for name, proportion in proportions.items():   
            split = filtered_datasets[name].train_test_split(test_size=(3000 * proportion) / len(filtered_datasets[name]))
            test_datasets.append(split['test'])
            train_split = split['train'].train_test_split(test_size=1-(train_num_data * proportion) / len(split['train']))['train']
            train_datasets.append(train_split)

        dataset, test_dataset = concatenate_datasets(train_datasets), concatenate_datasets(test_datasets)
    
    tokenizer.pad_token = tokenizer.eos_token
    
    column_names = dataset.column_names
    text_column_name = "text" if "text" in column_names else column_names[0]
    
    def tokenize_function(examples):
        return tokenizer(examples[text_column_name])

    dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=column_names,
        desc="Running tokenizer on dataset",
    )
    
    test_dataset = test_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=column_names,
        desc="Running tokenizer on dataset",
    )
    
    block_size = 1024
    def group_texts(examples):
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result


    dataset = dataset.map(
        group_texts,
        batched=True,
        desc=f"Grouping texts in chunks of {block_size}",
    )

    test_dataset = test_dataset.map(
        group_texts,
        batched=True,
        desc=f"Grouping texts in chunks of {block_size}",
    )
    
    return dataset, test_dataset

def valid_model(model, teacher_model, test_dataloader, device, best_layer, layer_intervals, rotary_emb=None):
    model.eval()
    teacher_model.eval()
    target_dtype = next(model.parameters()).dtype
    loss_fn = nn.MSELoss()
    total_loss = []
    
    with torch.no_grad():
        for batch in tqdm(test_dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            hidden_states = _forward_backbone_hidden_states(teacher_model, input_ids, attention_mask)
            input_data = hidden_states[best_layer].to(dtype=target_dtype)
            output_data = hidden_states[best_layer + layer_intervals].to(dtype=target_dtype)
            seq_len = input_data.shape[1]
            position_ids = torch.arange(0, seq_len, device=device).unsqueeze(0).expand(input_data.shape[0], -1)
            pred = _forward_layer(model, input_data, position_ids, rotary_emb=rotary_emb)
            if isinstance(pred, tuple):
                pred = pred[0]
            loss = loss_fn(pred, output_data)
            total_loss.append(loss.item())
            del hidden_states, input_ids, attention_mask, input_data, output_data, pred, loss
    
    return sum(total_loss) / len(total_loss)

def init_layer(replace_model_name, config, device, model, best_layer, layer_intervals):
    
    def init_opt_layer(model_dict, layer_dict, layer_idx):
        prefix = 'model.decoder.layers.{}'.format(layer_idx)
        mappings = {
            'self_attn.q_proj': ['weight', 'bias'],
            'self_attn.k_proj': ['weight', 'bias'],
            'self_attn.v_proj': ['weight', 'bias'],
            'self_attn.out_proj': ['weight', 'bias'],
            'self_attn_layer_norm': ['weight', 'bias'],
            'fc1': ['weight', 'bias'],
            'fc2': ['weight', 'bias'],
            'final_layer_norm': ['weight', 'bias']
        }
        
        for module, params in mappings.items():
            for param in params:
                layer_dict[f'{module}.{param}'] = model_dict[f'{prefix}.{module}.{param}']
        
        return layer_dict

    def init_llama_layer(model_dict, layer_dict, layer_idx):
        prefix = 'model.layers.{}'.format(layer_idx)
        mappings = {
            'self_attn.q_proj.weight': f'{prefix}.self_attn.q_proj.weight',
            'self_attn.k_proj.weight': f'{prefix}.self_attn.k_proj.weight',
            'self_attn.v_proj.weight': f'{prefix}.self_attn.v_proj.weight',
            'self_attn.o_proj.weight': f'{prefix}.self_attn.o_proj.weight',
            'mlp.gate_proj.weight': f'{prefix}.mlp.gate_proj.weight',
            'mlp.up_proj.weight': f'{prefix}.mlp.up_proj.weight',
            'mlp.down_proj.weight': f'{prefix}.mlp.down_proj.weight',
            'input_layernorm.weight': f'{prefix}.input_layernorm.weight',
            'post_attention_layernorm.weight': f'{prefix}.post_attention_layernorm.weight'
        }
        
        for target, source in mappings.items():
            layer_dict[target] = model_dict[source]
            
        return layer_dict

    if replace_model_name in ("phi_layer", "decoder_layer_copy"):
        replace_model = copy.deepcopy(model.model.layers[best_layer]).to(device)
        return replace_model
    if replace_model_name == "ffn_only":
        layer = model.model.layers[best_layer]
        if not hasattr(layer, "mlp"):
            raise ValueError("ffn_only is currently supported only for llama-like models exposing layer.mlp")
        replace_model = FFNOnlyWrapper(layer).to(device)
        return replace_model
    if replace_model_name == "opt_layer":
        replace_model = OPTDecoderLayer(config).to(device)
    elif replace_model_name == "llama_layer":
        replace_model = LlamaDecoderLayer(config, 0).to(device)

    model_dict = model.state_dict()
    layer_dict = replace_model.state_dict()
    
    if replace_model_name == "opt_layer":
        layer_dict = init_opt_layer(model_dict, layer_dict, best_layer)
    elif replace_model_name == "llama_layer": 
        layer_dict = init_llama_layer(model_dict, layer_dict, best_layer)

    replace_model.load_state_dict(layer_dict)
    
    return replace_model
        
def lightweight_model_train(model, tokenizer, device, layer_intervals, num_layer, cosine_num_data, 
              train_num_data, batch_size, epochs, lr, min_lr, wd, config, model_name, gradient_accumulation_step,
              cache_dir=None, quick_num_data=None, raw_first_n: bool = False,
              lightweight_kind: str = "decoder_layer_copy"):
    
    dataset = _load_streamline_training_dataset(model_name, tokenizer, cache_dir=cache_dir)
    dataset, test_dataset = process_datasets(
        dataset,
        train_num_data,
        tokenizer,
        quick_num_data=quick_num_data,
        raw_first_n=raw_first_n,
    )
    
    best_layer = get_cosine_similarity(model, dataset, cosine_num_data, device, 
                                     layer_intervals, num_layer)
    model = model.to(device).eval()

    model_name_l = str(model_name or "").lower()
    kind = str(lightweight_kind or "decoder_layer_copy").lower()
    if "opt" in model_name_l:
        if kind == "ffn":
            raise ValueError("lightweight_kind=ffn is not implemented for OPT in Streamline.")
        replace_model = init_layer("opt_layer", config, device, model, best_layer, layer_intervals)
    elif _is_llama_family_name(model_name) or ("phi" in model_name_l):
        if kind == "ffn":
            replace_model = init_layer("ffn_only", config, device, model, best_layer, layer_intervals)
        else:
            # For llama/qwen/gemma/phi-like decoder models, cloning the source layer
            # is the most robust init across HF model classes/configs.
            replace_model = init_layer("decoder_layer_copy", config, device, model, best_layer, layer_intervals)
    else:
        raise ValueError(f"Unknown model type: {model_name}")
    rotary_emb = getattr(model.model, "rotary_emb", None)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    train_dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=data_collator,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=data_collator,
    )
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(replace_model.parameters(), lr=lr, weight_decay=wd)
    target_dtype = next(replace_model.parameters()).dtype
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=len(train_dataloader)*epochs*0.01*0.5,
        num_training_steps=len(train_dataloader)*epochs*0.5,
        max_learning_rate=lr,
        min_learning_rate=min_lr,
    )

    best_loss = valid_model(
        replace_model,
        model,
        test_dataloader,
        device,
        best_layer,
        layer_intervals,
        rotary_emb=rotary_emb,
    )
    print("Before training, Validation_Loss:", best_loss)
    print("Starting training...")
    best_state_dict = None
    
    for epoch in range(epochs):
        replace_model.train()
        step = 0
        optimizer.zero_grad()
        
        for batch in tqdm(train_dataloader, desc=f"Epoch {epoch}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.no_grad():
                hidden_states = _forward_backbone_hidden_states(model, input_ids, attention_mask)
                input_data = hidden_states[best_layer].to(dtype=target_dtype)
                output_data = hidden_states[best_layer + layer_intervals].to(dtype=target_dtype)
            seq_len = input_data.shape[1]
            position_ids = torch.arange(0, seq_len, device=device).unsqueeze(0).expand(input_data.shape[0], -1)
            
            output = _forward_layer(replace_model, input_data, position_ids, rotary_emb=rotary_emb)
            output = output[0] if isinstance(output, tuple) else output
            
            loss = criterion(output, output_data)
            loss /= gradient_accumulation_step
            loss.backward()

            if (step + 1) % gradient_accumulation_step == 0:
                torch.nn.utils.clip_grad_norm_(replace_model.parameters(), max_norm=5)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            del hidden_states, input_ids, attention_mask, input_data, output_data, output, loss

            step += 1
        
        valid_loss = valid_model(
            replace_model,
            model,
            test_dataloader,
            device,
            best_layer,
            layer_intervals,
            rotary_emb=rotary_emb,
        )
        
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_state_dict = replace_model.state_dict()
            
        print(f"Epoch: {epoch}, Validation Loss: {valid_loss:.6f}")
        
        torch.cuda.empty_cache()
        gc.collect()
    
    replace_model.load_state_dict(best_state_dict)
    
    return replace_model, best_layer
