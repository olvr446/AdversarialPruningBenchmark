import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data import Subset
import torchvision
import torchvision.transforms as T

def get_loaders(root, batch_size, subset_size=None):
    train_list = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()]
    test_list = [T.ToTensor()]
    train_compose = T.Compose(train_list)
    test_compose = T.Compose(test_list)
    
    train_set = torchvision.datasets.CIFAR10(root, train=True, transform=train_compose, download=False)
    test_set = torchvision.datasets.CIFAR10(root, train=False, transform=test_compose, download=False)
    if subset_size is not None:
        train_set = Subset(train_set, range(subset_size))
        test_set = Subset(test_set, range(subset_size))

    train_loader = DataLoader(train_set, batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size, shuffle=False)

    return train_loader, test_loader