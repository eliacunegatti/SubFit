from transformers import DataCollatorForLanguageModeling
import torch
from tqdm import tqdm
import gc
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator

def _forward_backbone_hidden_states(model, input_ids, attention_mask):
    """Run only the transformer backbone to avoid allocating full-vocab logits."""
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

@torch.no_grad() 
def get_data(model, dataset, device, layer_intervals, best_layer, tokenizer, batch_size):
    input_list = []
    output_list = []

    accelerator = Accelerator()
    device = accelerator.device

    model = model.to(device)
    model.eval()

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    dataloader = DataLoader(
        dataset, 
        shuffle=True, 
        collate_fn=data_collator, 
        batch_size=batch_size
    )
    dataloader = accelerator.prepare(dataloader)
    try:
        total_steps = len(dataloader)
    except TypeError:
        total_steps = None

    print(
        f"[get_data] device={device} batch_size={batch_size} "
        f"best_layer={best_layer} interval={layer_intervals} "
        f"steps={total_steps if total_steps is not None else 'unknown'}"
    )

    try:
        for step, batch in tqdm(
            enumerate(dataloader),
            total=total_steps,
            desc="Collecting hidden states",
            leave=True,
        ):
        
            hidden_states = _forward_backbone_hidden_states(
                model,
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
            )

            input_tensor = hidden_states[best_layer].cpu()
            output_tensor = hidden_states[best_layer + layer_intervals].cpu()

            input_list += torch.unbind(input_tensor, dim=0)
            output_list += torch.unbind(output_tensor, dim=0)

            del hidden_states

            if step > 0 and step % 50 == 0:
                print(f"[get_data] step={step} collected={len(input_list)}")

    finally:
        accelerator.free_memory()
        torch.cuda.empty_cache()
        model.cpu()
        del model
        gc.collect()
    
    return input_list, output_list
