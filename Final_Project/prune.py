import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

# torch.manual_seed(0)
# lin = nn.Linear(4, 2, bias=False)
# print(lin.weight)

# prune.l1_unstructured(lin, name="weight", amount=0.5)

# print([n for n, _ in lin.named_parameters()])   # predict: is "weight" still a parameter?
# print([n for n, _ in lin.named_buffers()])      # predict
# print(lin.weight)                               # predict: which 4 entries are zero?
# print(lin.weight_orig)                          # predict: did these change?

def get_prunable(model, exclude = ("stem", "final")):
    param_list = []
    for name, module in model.named_modules():
        if (isinstance(module, (nn.Conv2d, nn.Linear))) and not any(x in name for x in exclude):
            param_list.append((module, "weight"))
    return param_list 
