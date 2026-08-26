import os
import random
import logging
import numpy as np
import torch
import torch.nn as nn
from types import MethodType
from transformers import AutoModelForCausalLM
from tqdm import tqdm
"""
Sets a fixed seed for the reproducibility of the results
"""
def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.backends.cudnn.deterministic = True

  logging.debug("Seed for reproducibility: %s", seed)


"""
Prints the number of parameters of the model
"""
def printModelStats(model, model_type):
  model_total_params = sum(p.numel() for p in model.parameters())
  main_model_total_params = sum(p.numel() for p in model.model.layers.parameters())
  logging.info(f"[{model_type}] Full number of parameters = {model_total_params}")
  logging.info(f"[{model_type}] Main model number of parameters = {main_model_total_params}")


def loadModel(model_name, cache_dir=None, token=None):
  logging.debug("Loading model: %s", model_name)

  # if (
  #   "llama" in model_name.lower()
  #   or "phi-3" in model_name.lower()
  #   or "qwen2" in model_name.lower() or "phi-2" in model_name.lower()
  # ):
  dtype = torch.bfloat16
  # else:
  #dtype = torch.float16

  hf_token = token if token is not None else os.getenv("HF_TOKEN")
  model = AutoModelForCausalLM.from_pretrained(
    model_name,
    use_cache=False,
    torch_dtype=dtype,
    device_map="auto",
    cache_dir=cache_dir,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    token=hf_token,
  )
  
  return model



def maskModel(model, attn_mask, mlp_mask):
    """
    Monkey‐patches LlamaDecoderLayer blocks to zero‐out attention, MLP, or the whole layer.
    attn_mask, mlp_mask: lists of 0/1 of length num_layers (1 = mask, 0 = keep).
    """
    for i, (am, mm) in enumerate(zip(attn_mask, mlp_mask)):
        layer = model.model.layers[i]

        # full-block mask
        if am and mm:
            layer._orig_forward = layer.forward
            def block_forward(self, hidden_states, *args, **kwargs):
                # return a 1-tuple like the real forward
                return (hidden_states,)
            layer.forward = MethodType(block_forward, layer)

        # attention-only mask
        elif am and not mm:
            attn = layer.self_attn
            attn._orig_forward = attn.forward
            def attn_forward(self, hidden_states, *args, **kwargs):
                # Preserve model-specific attention return arity (2 vs 3, etc.)
                # so decoder-layer unpacking remains valid across model families.
                out_arity = getattr(self, "_mask_out_arity", None)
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
                    self._mask_out_arity = out_arity
                attn_out = torch.zeros_like(hidden_states)
                if int(out_arity) <= 1:
                    return attn_out
                return tuple([attn_out] + [None] * (int(out_arity) - 1))
            attn.forward = MethodType(attn_forward, attn)

        # MLP-only mask
        elif not am and mm:
            # safe lookup of the feed‐forward submodule
            if hasattr(layer, "mlp"):
                ff = layer.mlp
            elif hasattr(layer, "feed_forward"):
                ff = layer.feed_forward
            else:
                raise AttributeError(f"Layer {i} has no mlp or feed_forward")
            ff._orig_forward = ff.forward
            def mlp_forward(self, hidden_states, *args, **kwargs):
                return torch.zeros_like(hidden_states)
            ff.forward = MethodType(mlp_forward, ff)


def unmaskModel(model, attn_mask, mlp_mask):
    """
    Restores any monkey‐patched methods on each layer or submodule.
    """
    for i, (am, mm) in enumerate(zip(attn_mask, mlp_mask)):
        layer = model.model.layers[i]

        # full-block restore
        if am and mm and hasattr(layer, "_orig_forward"):
            layer.forward = layer._orig_forward
            delattr(layer, "_orig_forward")

        # attention-only restore
        elif am and not mm:
            attn = layer.self_attn
            if hasattr(attn, "_orig_forward"):
                attn.forward = attn._orig_forward
                delattr(attn, "_orig_forward")
            if hasattr(layer, "_orig_post_attention_layernorm"):
                layer.post_attention_layernorm = layer._orig_post_attention_layernorm
                delattr(layer, "_orig_post_attention_layernorm")

        # MLP-only restore
        elif not am and mm:
            if hasattr(layer, "mlp"):
                ff = layer.mlp
            elif hasattr(layer, "feed_forward"):
                ff = layer.feed_forward
            else:
                # nothing to restore
                continue

            if hasattr(ff, "_orig_forward"):
                ff.forward = ff._orig_forward
                delattr(ff, "_orig_forward")
            if hasattr(layer, "_orig_post_feedforward_layernorm"):
                layer.post_feedforward_layernorm = layer._orig_post_feedforward_layernorm
                delattr(layer, "_orig_post_feedforward_layernorm")
