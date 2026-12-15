import torch.nn as nn
from evaluations import evaluate
from attacks import pgd_attack

def basic_train(model, train_loader, test_loader, device, criterion, opt, epochs):
    for epoch in range(epochs):
        loss_tracker = 0
        num_batches = len(train_loader)
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            loss = criterion(output, labels)
            loss_tracker += loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(model, test_loader, device)
        print(epoch, loss_tracker/num_batches, acc)

def adversarial_train(model, train_train_loader, test_train_loader, device, criterion, opt, epochs, eps, alpha, steps):
    for epoch in range(epochs):
        loss_tracker = 0
        num_batches = len(train_train_loader)
        model.train()
        for images, labels in train_train_loader:
            images = images.to(device)
            labels = labels.to(device)
            images_adv = pgd_attack(model, nn.CrossEntropyLoss(), images, labels, eps, alpha, steps)
            output = model(images_adv)
            loss = criterion(output, labels)
            loss_tracker += loss.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = evaluate(model, test_train_loader, device)
        print(epoch, loss_tracker/num_batches, acc)










