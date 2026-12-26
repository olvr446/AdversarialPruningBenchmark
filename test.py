import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
x = torch.tensor([1., 4., 9.])
print(torch.cumsum(x, dim=0))                                        # predict
print(torch.flip(torch.cumsum(torch.flip(x, [0]), dim=0), [0]))     # predict