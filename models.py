import torch.nn as nn
import torchvision


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))


class BaselineCNN(nn.Module):
    def __init__(self, n=6):
        super().__init__()
        self.features = nn.Sequential(block(1, 32), block(32, 64),
                                      block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(256, n))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, num_classes=6, pretrained=True):
    """回傳 (model, 輸入通道數)"""
    if name == "baseline":
        return BaselineCNN(num_classes), 1
    if name == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m, 3
    if name == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m, 3
    raise ValueError(name)


def cam_layer(model, name):
    """Grad-CAM 的目標層"""
    return {"baseline": lambda: model.features[-1],
            "resnet18": lambda: model.layer4,
            "efficientnet_b0": lambda: model.features[-1]}[name]()
