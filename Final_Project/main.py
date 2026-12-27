import torch
import torch.nn as nn
import torchvision.transforms as T
from data import get_loaders
from newResNet18 import ResNet18
from train import basic_train, adversarial_train
from evaluations import robust_evaluate
from prune import lwm_prune
from prune import lamp_prune
from prune import sparsity

def load_model(device, path):
    model = ResNet18().to(device)
    state_dict = torch.load(path, map_location = device)
    model.load_state_dict(state_dict)
    return model



if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_loader, test_loader = get_loaders("./my_datadir/CIFAR10", 128, 2000)

    # basic_train(base_model, train_loader, test_loader, device, nn.CrossEntropyLoss(), base_opt, 5)
    # torch.save(base_model.state_dict(), base_path)
    # print(robust_evaluate(base_model, test_loader, device, 8/255, 2/255, 20))

    # adversarial_train(adv_model, train_loader, test_loader, device, nn.CrossEntropyLoss(), adv_opt, 5, 8/255, 2/255, 7)
    # torch.save(adv_model.state_dict(), adv_path)
    # print(robust_evaluate(adv_model, test_loader, device, 8/255, 2/255, 20))

    # base_opt = torch.optim.SGD(base_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    # adv_opt = torch.optim.SGD(adv_model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    
    path = "final_project/saves/adv_save.pt"

    model = load_model(device, path)
    print("Dense:")
    sparsity(model)

    lwm_prune(model, 0.9)
    print("LWM (0.9)")
    sparsity(model)

    model = load_model(device, path)
    lamp_prune(model, 0.9)
    print("LAMP (0.9)")
    sparsity(model)