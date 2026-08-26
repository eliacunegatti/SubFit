import torch
from tqdm import tqdm
import gc


def generate_unique_index(start, end, length):
    return torch.randperm(end - start)[:length].tolist()

def tokenwise_similarity(v1, v2):
    """
    Mean diagonal cosine similarity between two hidden-state sequences.
    Returns value in [0, 1] as in the original implementation (0.5 + 0.5*cos).
    """
    n = min(v1.size(0), v2.size(0))
    if n == 0:
        return 0.0
    x = v1[:n]
    y = v2[:n]
    x = torch.nn.functional.normalize(x, p=2, dim=1)
    y = torch.nn.functional.normalize(y, p=2, dim=1)
    cos = (x * y).sum(dim=1)
    cos = torch.nan_to_num(cos, nan=0.0, posinf=0.0, neginf=0.0)
    return float((0.5 + 0.5 * cos).mean().item())

def _forward_backbone_hidden_states(model, input_ids):
    """Run only the transformer backbone to avoid allocating full-vocab logits."""
    if hasattr(model, "model"):
        return model.model(input_ids=input_ids, output_hidden_states=True, return_dict=True, use_cache=False).hidden_states
    if hasattr(model, "transformer"):
        return model.transformer(input_ids=input_ids, output_hidden_states=True, return_dict=True, use_cache=False).hidden_states
    return model(input_ids=input_ids, output_hidden_states=True, return_dict=True, use_cache=False).hidden_states

@torch.no_grad() 
def get_cosine_similarity(model, dataset, num_data, device, layer_intervals, num_layer):
    assert len(dataset) > num_data
    model = model.to(device)
    data_index = generate_unique_index(0, len(dataset), num_data)
    num_pairs = num_layer - layer_intervals + 1
    sim_sum = [0.0 for _ in range(num_pairs)]
    sim_cnt = [0 for _ in range(num_pairs)]

    for i in tqdm(data_index, desc="Collecting hidden states"):
        input_ids = torch.tensor(dataset[i]['input_ids'])
        if len(input_ids.shape) != 2:
            input_ids = input_ids.reshape(1, -1)
        input_ids = input_ids.to(device)

        hidden_states = _forward_backbone_hidden_states(model, input_ids)
        hidden_states = [h[0] for h in hidden_states]

        for j in range(num_pairs):
            sim = tokenwise_similarity(hidden_states[j], hidden_states[j + layer_intervals])
            sim_sum[j] += sim
            sim_cnt[j] += 1

        del hidden_states
        del input_ids

    print('Calculating cosine similarity...')
    similarities = [
        (sim_sum[j] / sim_cnt[j]) if sim_cnt[j] > 0 else 0.0
        for j in range(num_pairs)
    ]
    similarities_tensor = torch.tensor(similarities)
    best_layer = torch.argmax(similarities_tensor).item()
    best_cosine = similarities[best_layer]
    
    for i, sim in enumerate(similarities):
        print(f'The cosine similarity between hidden_states {i} and hidden_states {i + layer_intervals} is {sim:.4f}')
    
    print(f'The highest cosine similarity comes from hidden_states {best_layer} and hidden_states {best_layer + layer_intervals}, with a value of {best_cosine:.4f}')

    model.cpu()
    del model
    torch.cuda.empty_cache()  
    
    return best_layer
