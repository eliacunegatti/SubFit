from transformers import (
    AutoModelForCausalLM, 
    AutoConfig, 
    AutoTokenizer, 
    HfArgumentParser,
    DataCollatorForLanguageModeling
)
from typing import List, Optional, Tuple, Union, Dict
import os
import torch
import torch.nn as nn
import copy

from datasets import load_dataset, load_from_disk, concatenate_datasets
from args import TrainingArguments, ModelArguments
from LLM_Streamline.train_lightweightnetwork import FFNOnlyWrapper, lightweight_model_train

def _is_llama_family_name(model_name: str) -> bool:
    lower = str(model_name or "").lower()
    return any(tag in lower for tag in ("llama", "mistral", "qwen", "gemma", "deepseek"))

def replace_lightweight_network(model, lightweight_network, pruned_model, best_layer, layer_intervals, model_name, num_layers):
    pruned_layers = [i for i in range(best_layer+1, best_layer+layer_intervals)]
    use_ffn_wrapper = isinstance(lightweight_network, FFNOnlyWrapper)

    replace_weight = lightweight_network.state_dict()
    pruned_weight = pruned_model.state_dict()
    weight = model.state_dict()

    if _is_llama_family_name(model_name):
        # Copy all compatible non-layer tensors (embeddings, final norms, lm_head, etc.).
        for k, v in list(pruned_weight.items()):
            if k.startswith("model.layers."):
                continue
            src = weight.get(k)
            if src is not None and src.shape == v.shape:
                pruned_weight[k] = src

        replace_slot = None
        j = 0
        for i in range(num_layers):
            if i in pruned_layers:
                continue
            elif i == best_layer:
                replace_slot = j
                if use_ffn_wrapper:
                    # Keep the slot initialized from the source layer; we swap the
                    # actual module object after loading the compatible state_dict.
                    src_prefix = f"model.layers.{i}."
                    dst_prefix = f"model.layers.{j}."
                    for sk, sv in weight.items():
                        if not sk.startswith(src_prefix):
                            continue
                        tail = sk[len(src_prefix):]
                        dk = dst_prefix + tail
                        if dk in pruned_weight and pruned_weight[dk].shape == sv.shape:
                            pruned_weight[dk] = sv
                else:
                    # Replacement layer is a full decoder-layer copy: map all sub-keys.
                    for rk, rv in replace_weight.items():
                        dst = f"model.layers.{j}.{rk}"
                        if dst in pruned_weight and pruned_weight[dst].shape == rv.shape:
                            pruned_weight[dst] = rv
            else:
                src_prefix = f"model.layers.{i}."
                dst_prefix = f"model.layers.{j}."
                for sk, sv in weight.items():
                    if not sk.startswith(src_prefix):
                        continue
                    tail = sk[len(src_prefix):]
                    dk = dst_prefix + tail
                    if dk in pruned_weight and pruned_weight[dk].shape == sv.shape:
                        pruned_weight[dk] = sv
            j += 1

    elif "opt" in model_name or "OPT" in model_name:
        pruned_weight['model.decoder.embed_tokens.weight'] = weight['model.decoder.embed_tokens.weight']
        pruned_weight['model.decoder.embed_positions.weight'] = weight['model.decoder.embed_positions.weight']
        pruned_weight['model.decoder.final_layer_norm.weight'] = weight['model.decoder.final_layer_norm.weight']
        pruned_weight['model.decoder.final_layer_norm.bias'] = weight['model.decoder.final_layer_norm.bias']
        pruned_weight['lm_head.weight'] = weight['lm_head.weight']

        j = 0
        for i in range(num_layers):
            if i in pruned_layers:
                continue
            elif i == best_layer:
                pruned_weight['model.decoder.layers.{}.self_attn.q_proj.weight'.format(j)] = replace_weight['self_attn.q_proj.weight']
                pruned_weight['model.decoder.layers.{}.self_attn.k_proj.weight'.format(j)] = replace_weight['self_attn.k_proj.weight']
                pruned_weight['model.decoder.layers.{}.self_attn.v_proj.weight'.format(j)] = replace_weight['self_attn.v_proj.weight']
                pruned_weight['model.decoder.layers.{}.self_attn.out_proj.weight'.format(j)] = replace_weight['self_attn.out_proj.weight']
                pruned_weight['model.decoder.layers.{}.self_attn.q_proj.bias'.format(j)] = replace_weight['self_attn.q_proj.bias']
                pruned_weight['model.decoder.layers.{}.self_attn.k_proj.bias'.format(j)] = replace_weight['self_attn.k_proj.bias']
                pruned_weight['model.decoder.layers.{}.self_attn.v_proj.bias'.format(j)] = replace_weight['self_attn.v_proj.bias']
                pruned_weight['model.decoder.layers.{}.self_attn.out_proj.bias'.format(j)] = replace_weight['self_attn.out_proj.bias']
                pruned_weight['model.decoder.layers.{}.self_attn_layer_norm.weight'.format(j)] = replace_weight['self_attn_layer_norm.weight']
                pruned_weight['model.decoder.layers.{}.self_attn_layer_norm.bias'.format(j)] = replace_weight['self_attn_layer_norm.bias']
                pruned_weight['model.decoder.layers.{}.fc1.weight'.format(j)] = replace_weight['fc1.weight']
                pruned_weight['model.decoder.layers.{}.fc1.bias'.format(j)] = replace_weight['fc1.bias']
                pruned_weight['model.decoder.layers.{}.fc2.weight'.format(j)] = replace_weight['fc2.weight']
                pruned_weight['model.decoder.layers.{}.fc2.bias'.format(j)] = replace_weight['fc2.bias']
                pruned_weight['model.decoder.layers.{}.final_layer_norm.weight'.format(j)] = replace_weight['final_layer_norm.weight']
                pruned_weight['model.decoder.layers.{}.final_layer_norm.bias'.format(j)] = replace_weight['final_layer_norm.bias']     
            else:
                pruned_weight['model.decoder.layers.{}.self_attn.q_proj.weight'.format(j)] = weight['model.decoder.layers.{}.self_attn.q_proj.weight'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn.k_proj.weight'.format(j)] = weight['model.decoder.layers.{}.self_attn.k_proj.weight'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn.v_proj.weight'.format(j)] = weight['model.decoder.layers.{}.self_attn.v_proj.weight'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn.out_proj.weight'.format(j)] = weight['model.decoder.layers.{}.self_attn.out_proj.weight'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn.q_proj.bias'.format(j)] = weight['model.decoder.layers.{}.self_attn.q_proj.bias'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn.k_proj.bias'.format(j)] = weight['model.decoder.layers.{}.self_attn.k_proj.bias'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn.v_proj.bias'.format(j)] = weight['model.decoder.layers.{}.self_attn.v_proj.bias'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn.out_proj.bias'.format(j)] = weight['model.decoder.layers.{}.self_attn.out_proj.bias'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn_layer_norm.weight'.format(j)] = weight['model.decoder.layers.{}.self_attn_layer_norm.weight'.format(i)]
                pruned_weight['model.decoder.layers.{}.self_attn_layer_norm.bias'.format(j)] = weight['model.decoder.layers.{}.self_attn_layer_norm.bias'.format(i)]
                pruned_weight['model.decoder.layers.{}.fc1.weight'.format(j)] = weight['model.decoder.layers.{}.fc1.weight'.format(i)]
                pruned_weight['model.decoder.layers.{}.fc1.bias'.format(j)] = weight['model.decoder.layers.{}.fc1.bias'.format(i)]
                pruned_weight['model.decoder.layers.{}.fc2.weight'.format(j)] = weight['model.decoder.layers.{}.fc2.weight'.format(i)]
                pruned_weight['model.decoder.layers.{}.fc2.bias'.format(j)] = weight['model.decoder.layers.{}.fc2.bias'.format(i)]
                pruned_weight['model.decoder.layers.{}.final_layer_norm.weight'.format(j)] = weight['model.decoder.layers.{}.final_layer_norm.weight'.format(i)]
                pruned_weight['model.decoder.layers.{}.final_layer_norm.bias'.format(j)] = weight['model.decoder.layers.{}.final_layer_norm.bias'.format(i)]     
            j += 1
    
    pruned_model.load_state_dict(pruned_weight)
    if _is_llama_family_name(model_name) and use_ffn_wrapper:
        if replace_slot is None:
            raise RuntimeError("Failed to locate replacement slot for Streamline FFN wrapper.")
        target_layer = pruned_model.model.layers[replace_slot]
        target_device = next(target_layer.parameters()).device
        target_dtype = next(target_layer.parameters()).dtype
        pruned_model.model.layers[replace_slot] = copy.deepcopy(lightweight_network).to(
            device=target_device,
            dtype=target_dtype,
        )

    return pruned_model

def parse_hf_args():
    parser = HfArgumentParser((ModelArguments, TrainingArguments))
    args, training_args, _ = parser.parse_args_into_dataclasses(
        return_remaining_strings=True)

    return args, training_args

def run():
    args, training_args = parse_hf_args()
    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)
    model_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    config = AutoConfig.from_pretrained(
        args.model_name, trust_remote_code=True, cache_dir=args.cache_dir
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True, cache_dir=args.cache_dir
    )
    tokenizer.pad_token = tokenizer.eos_token

    lightweight_network, best_layer = lightweight_model_train(
        model,
        tokenizer,
        'cuda',
        training_args.layer_intervals + 1,
        config.num_hidden_layers,
        training_args.cosine_num_data,
        training_args.train_num_data,
        training_args.batch_size,
        training_args.epoches,
        training_args.lr,
        training_args.min_lr,
        training_args.wd,
        config,
        args.model_name,
        training_args.gradient_accumulation_step,
        cache_dir=args.cache_dir,
        quick_num_data=training_args.quick_num_data,
        raw_first_n=training_args.raw_first_n,
        lightweight_kind=training_args.lightweight_kind,
    )

    config.num_hidden_layers -=  training_args.layer_intervals
    pruned_model = AutoModelForCausalLM.from_config(config)
    pruned_model = replace_lightweight_network(model, lightweight_network, pruned_model, best_layer, training_args.layer_intervals+1, args.model_name, config.num_hidden_layers+training_args.layer_intervals)
    
    out_dir = training_args.output_dir if (
        getattr(training_args, "output_dir", None) and training_args.output_dir != "./pruned_model"
    ) else '{}-llm-streamline-mseloss'.format(args.model_name)
    os.makedirs(out_dir, exist_ok=True)
    pruned_model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return pruned_model
    
