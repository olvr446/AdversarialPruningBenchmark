import torch

def fgsm_attack(model, criterion, images, labels, eps):
    is_training = model.training
    if is_training:
        model.eval()
    imgs = images.detach().requires_grad_(True)
    output = model(imgs)
    loss = criterion(output, labels)
    g, = torch.autograd.grad(loss, imgs)
    imgs_step = images + torch.sign(g) * eps
    imgs_adv = imgs_step.clamp(0.0, 1.0)
    if is_training:
        model.train()
    return imgs_adv.detach()

def pgd_attack(model, criterion, images, labels, eps, alpha, steps):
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