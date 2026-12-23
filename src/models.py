"""Лёгкие CNN и адаптация torchvision архитектур."""

import torch
from torch import nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    mobilenet_v3_small,
    resnet18,
)


class BaselineCNN(nn.Module):
    """Компактная CNN-baseline для изображений 1x28x28."""

    def __init__(self, num_classes: int = 10) -> None:
        """Создаёт три свёрточных блока и компактную голову.

        :param num_classes: количество выходных классов
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Вычисляет class logits.

        :param x: батч изображений формы [N, C, H, W]
        :return: logits формы [N, num_classes]
        """
        return self.classifier(self.features(x))


def set_trainable(model: nn.Module, strategy: str, architecture: str) -> int:
    """Настраивает обучаемые параметры согласно стратегии transfer learning.

    :param model: torchvision модель с адаптированной головой
    :param strategy: scratch, feature_extraction или fine_tuning
    :param architecture: resnet18 либо mobilenet_v3_small
    :return: количество параметров, доступных optimizer
    """
    for parameter in model.parameters():
        parameter.requires_grad = True
    if strategy == "feature_extraction":
        for parameter in model.parameters():
            parameter.requires_grad = False
        head = model.fc if architecture == "resnet18" else model.classifier
        for parameter in head.parameters():
            parameter.requires_grad = True
    elif strategy == "fine_tuning":
        for parameter in model.parameters():
            parameter.requires_grad = False
        if architecture == "resnet18":
            modules = [model.layer4, model.fc]
        else:
            modules = [model.features[-2:], model.classifier]
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad = True
    elif strategy != "scratch":
        raise ValueError(f"Неизвестная стратегия обучения: {strategy}")
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_model(
    architecture: str,
    num_classes: int = 10,
    pretrained: bool = False,
    dropout: float = 0.2,
    strategy: str = "scratch",
) -> tuple[nn.Module, int]:
    """Создаёт модель с нужным классификатором и trainable layers.

    :param architecture: baseline_cnn, resnet18 или mobilenet_v3_small
    :param num_classes: количество классов
    :param pretrained: загрузить ли ImageNet-веса torchvision (требуется интернет при первом запуске)
    :param dropout: dropout в классификаторе готовой модели
    :param strategy: scratch, feature_extraction либо fine_tuning
    :return: модель и количество обучаемых параметров
    """
    if architecture == "baseline_cnn":
        if pretrained or strategy != "scratch":
            raise ValueError("BaselineCNN поддерживает только обучение с нуля")
        model = BaselineCNN(num_classes)
        return model, sum(p.numel() for p in model.parameters() if p.requires_grad)

    if architecture == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    elif architecture == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[2] = nn.Dropout(dropout)
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Неизвестная архитектура: {architecture}")

    trainable = set_trainable(model, strategy, architecture)
    return model, trainable
