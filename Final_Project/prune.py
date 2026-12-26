import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

def get_prunable(model, exclude = ("stem", "final")):
    param_list = []
    for name, module in model.named_modules():
        if (isinstance(module, (nn.Conv2d, nn.Linear))) and not any(x in name for x in exclude):
            param_list.append((module, "weight"))
    return param_list 

def lwm_prune(model, scores):
    params = get_prunable(model)
    prune.global_unstructured(
        params,
        pruning_method = prune.L1Unstructured,
        amount = scores
    )
def lamp_scores(weight):
    w = weight.detach().flatten()
    w_2 = torch.square(w)
    sorted, indeces = torch.sort(w_2, descending=False)
    denominator = torch.flip(torch.cumsum(torch.flip(sorted, [0]), dim = 0), [0])
    sorted_scores = sorted / denominator
    ordered_sorted_scores = sorted_scores.gather(0, indeces.argsort(0))
    final_scores = torch.reshape(ordered_sorted_scores, weight.shape)
    return final_scores

def sparsity(model):
    print(
        "Sparsity in stage1.weight: {:.2f}%".format(
            float(torch.sum(model.stage1.weight == 0)) * 100.
            / float(model.stage1.weight.nelement())
        )
    )
    print(
        "Sparsity in stage2.weight: {:.2f}%".format(
            float(torch.sum(model.stage2.weight == 0)) * 100.
            / float(model.stage2.weight.nelement())
        )
    )
    print(
        "Sparsity in stage3.weight: {:.2f}%".format(
            float(torch.sum(model.stage3.weight == 0)) * 100.
            / float(model.stage3.weight.nelement())
        )
    )
    print(
        "Sparsity in stage4.weight: {:.2f}%".format(
            float(torch.sum(model.stage4.weight == 0)) * 100.
            / float(model.stage4.weight.nelement())
        )
    )
