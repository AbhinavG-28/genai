import torch
from src.dataset import get_dataloaders
from src.model import get_model
from src.train import train


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using:", device)

    train_loader, val_loader, test_loader, num_classes = get_dataloaders()
    model = get_model(num_classes)

    train(model, train_loader, val_loader, device)


if __name__ == "__main__":
    main()