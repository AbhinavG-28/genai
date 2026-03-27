import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from src.model import unfreeze_partial


def mixup(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0)).to(x.device)
    return lam*x + (1-lam)*x[idx], y, y[idx], lam


def train_epoch(model, loader, opt, crit, device, scaler):
    model.train()
    correct, total = 0, 0

    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)
        x, y1, y2, lam = mixup(x, y)

        opt.zero_grad()
        with autocast():
            out = model(x)
            loss = lam*crit(out, y1) + (1-lam)*crit(out, y2)

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)

    return correct / total


def validate(model, loader, device):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

    return correct / total


def train(model, train_loader, val_loader, device):
    model.to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler()

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)

    best = 0

    for e in range(5):
        ta = train_epoch(model, train_loader, opt, crit, device, scaler)
        va = validate(model, val_loader, device)
        sched.step()

        print(f"P1 {e+1}: Train {ta*100:.2f}% | Val {va*100:.2f}%")

        if va > best:
            best = va
            torch.save(model.state_dict(), "outputs/best.pth")

    model = unfreeze_partial(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for e in range(25):
        ta = train_epoch(model, train_loader, opt, crit, device, scaler)
        va = validate(model, val_loader, device)
        sched.step()

        print(f"P2 {e+1}: Train {ta*100:.2f}% | Val {va*100:.2f}%")

        if va > best:
            best = va
            torch.save(model.state_dict(), "outputs/best.pth")

    print("Best Accuracy:", best)