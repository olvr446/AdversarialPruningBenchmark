import torch
import torch.nn as nn
from attacks import pgd_attack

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
        adv_images = pgd_attack(model, nn.CrossEntropyLoss(), images, labels, eps, alpha, steps)
        with torch.no_grad():
            output = model(adv_images)
            predictions = output.argmax(dim=1)
            total_img_count += len(images)
            correct_pred_count += (predictions == labels).sum().item()
    accuracy_pct = (correct_pred_count / total_img_count) * 100
    return accuracy_pct