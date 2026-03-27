import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter


def evaluate(model, test_loader, device, class_names=None):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images  = images.to(device)
            outputs = model(images)
            preds   = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = np.mean(all_preds == all_labels)

    print(f"\n{'='*50}")
    print(f"Test Accuracy : {acc*100:.2f}%")
    print(f"{'='*50}")

    if class_names:
        print("\nClassification Report (first 20 classes):")
        print(classification_report(
            all_labels, all_preds,
            target_names=class_names,
            labels=list(range(min(20, len(class_names))))
        ))

    return acc, all_preds, all_labels


def plot_history(history, phase1_epochs=5,
                 save_path='outputs/training_curves.png'):
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('EfficientNet-B3 — Stanford Cars Training History', fontsize=13)

    ax1.plot(epochs, history['train_loss'], label='Train Loss', color='steelblue')
    ax1.plot(epochs, history['val_loss'],   label='Val Loss',   color='coral')
    ax1.axvline(x=phase1_epochs, color='gray', linestyle='--',
                alpha=0.7, label='Phase 2 start')
    ax1.set_title('Loss'); ax1.set_xlabel('Epoch')
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a*100 for a in history['train_acc']],
             label='Train Acc', color='steelblue')
    ax2.plot(epochs, [a*100 for a in history['val_acc']],
             label='Val Acc',   color='coral')
    ax2.axvline(x=phase1_epochs, color='gray', linestyle='--',
                alpha=0.7, label='Phase 2 start')
    ax2.set_title('Accuracy (%)'); ax2.set_xlabel('Epoch')
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved → {save_path}")


def plot_confusion_matrix(all_labels, all_preds, class_names,
                           save_path='outputs/confusion_matrix.png',
                           top_n=20):
    top_classes = [c for c, _ in Counter(all_labels).most_common(top_n)]
    mask        = np.isin(all_labels, top_classes)
    cm          = confusion_matrix(all_labels[mask], all_preds[mask],
                                   labels=top_classes)
    names       = [class_names[i][:22] for i in top_classes]

    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=names, yticklabels=names)
    plt.title(f'Confusion Matrix — Top {top_n} Classes')
    plt.ylabel('True Label'); plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right', fontsize=7)
    plt.yticks(rotation=0,  fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved → {save_path}")