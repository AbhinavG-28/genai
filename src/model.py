import torch.nn as nn
import torchvision.models as models


def get_model(num_classes):
    model = models.efficientnet_b4(
        weights=models.EfficientNet_B4_Weights.DEFAULT
    )

    for p in model.features.parameters():
        p.requires_grad = False

    in_f = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_f, num_classes)
    )

    return model


def unfreeze_partial(model):
    for name, p in model.named_parameters():
        if "features.6" in name or "features.7" in name:
            p.requires_grad = True
    return model