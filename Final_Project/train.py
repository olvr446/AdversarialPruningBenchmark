from newResNet18 import ResNet18
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data import Subset
import torchvision
import torchvision.transforms as T

train_list = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()]
test_list = [T.ToTensor()]
train_compose = T.Compose(train_list)
test_compose = T.Compose(test_list)
train_set = torchvision.datasets.CIFAR10("./my_datadir/CIFAR10", train=True, transform=train_compose, download=False)
test_set = torchvision.datasets.CIFAR10("./my_datadir/CIFAR10", train=False, transform=test_compose, download=False)
small_set = Subset(train_set, range(2000))
small_test_set = Subset(test_set, range(2000))
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)
small_loader = DataLoader(small_set, batch_size=128, shuffle=True)
small_test_loader = DataLoader(small_test_set, batch_size=128, shuffle=False)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = ResNet18().to(device)
criterion = nn.CrossEntropyLoss()
opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)

def basic_train(model, loader, device):
    for epoch in range(5):
        loss_tracker = 0
        num_batches = len(loader)
        model.train()
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            loss = criterion(output, labels)
            loss_tracker += loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(model, small_test_loader, device)
        print(epoch, loss_tracker/num_batches, acc)

def adversarial_train(model, loader, device):
    for epoch in range(5):
        loss_tracker = 0
        num_batches = len(loader)
        model.train()
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            images_adv = pgd_attack(model, images, labels, 8/255, 2/255, 7)
            output = model(images_adv)
            loss = criterion(output, labels)
            loss_tracker += loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(model, small_test_loader, device)
        print(epoch, loss_tracker/num_batches, acc)
    

def evaluate(model, loader, device):
    model.eval()
    correct_pred_count = 0
    total_img_count = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            predictions = output.argmax(dim=1)
            total_img_count += len(images)
            correct_pred_count += (predictions == labels).sum().item()
    accuracy_pct = (correct_pred_count / total_img_count) * 100
    return accuracy_pct

def robust_evaluate(model, loader, device, eps, alpha, steps):
    model.eval()
    correct_pred_count = 0
    total_img_count = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        adv_images =  pgd_attack(model, images, labels, eps, alpha, steps)
        with torch.no_grad():
            output = model(adv_images)
            predictions = output.argmax(dim=1)
            total_img_count += len(images)
            correct_pred_count += (predictions == labels).sum().item()
    accuracy_pct = (correct_pred_count / total_img_count) * 100
    return accuracy_pct

def fgsm_attack(model, images, labels, eps):
    model.eval()
    imgs = images.detach().requires_grad_(True)
    output = model(imgs)

    loss = criterion(output, labels)
    g, = torch.autograd.grad(loss, imgs)
    imgs_step = images + torch.sign(g) * eps
    imgs_adv = imgs_step.clamp(0.0, 1.0)

    model.train()
    return imgs_adv.detach()

def pgd_attack(model, images, labels, eps, alpha, steps):
    is_training = model.training
    if is_training:
        model.eval()
    delta_orig = torch.empty_like(images).uniform_(-eps, eps)
    imgs_clamped = (images + delta_orig).clamp(0.0, 1.0)
    delta = imgs_clamped - images
    for i in range(steps):
        delta.requires_grad_(True)
        output = model(images + delta)

        loss = criterion(output, labels)
        g, = torch.autograd.grad(loss, delta)
        delta_step = delta + torch.sign(g) * alpha
        delta_adv = delta_step.clamp(-eps, eps)
        imgs_clamped = torch.clamp(images + delta_adv, 0.0, 1.0).detach()
        delta = imgs_clamped - images
    if is_training:
        model.train()
    return images + delta

basic_train(model, small_loader, device)
# print(evaluate(model, small_test_loader, device))
# print(robust_evaluate(model, small_test_loader, device, 8/255, 2/255, 7))
print(robust_evaluate(model, small_test_loader, device, 8/255, 2/255, 20))

adversarial_train(model, small_loader, device)

# print(evaluate(model, small_test_loader, device))
print(robust_evaluate(model, small_test_loader, device, 8/255, 2/255, 20))










