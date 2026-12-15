import torch
import torch.nn as nn
import torchvision.transforms as T
from data import get_loaders
from newResNet18 import ResNet18
from train import basic_train, adversarial_train
from evaluations import robust_evaluate
from prune import get_prunable

if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    base_model = ResNet18().to(device)
    torch.manual_seed(0)
    adv_model = ResNet18().to(device)
    train_loader, test_loader = get_loaders("./my_datadir/CIFAR10", 128, 2000)

    base_opt = torch.optim.SGD(base_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    adv_opt = torch.optim.SGD(adv_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    
    base_path = "final_project/saves/base_save.pt"
    adv_path = "final_project/saves/adv_save.pt"

    params = get_prunable(base_model)

    # basic_train(base_model, train_loader, test_loader, device, nn.CrossEntropyLoss(), base_opt, 5)
    # torch.save(base_model.state_dict(), base_path)
    # print(robust_evaluate(base_model, test_loader, device, 8/255, 2/255, 20))

    # adversarial_train(adv_model, train_loader, test_loader, device, nn.CrossEntropyLoss(), adv_opt, 5, 8/255, 2/255, 7)
    # torch.save(adv_model.state_dict(), adv_path)
    # print(robust_evaluate(adv_model, test_loader, device, 8/255, 2/255, 20))
