"""Загрузка, разбиение и преобразования Fashion-MNIST."""

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from configs import DATA_DIR, ExperimentConfig


CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def repeat_channels(image: torch.Tensor) -> torch.Tensor:
    """Повторяет grayscale канал 3 раза для совместимости с RGB моделями.

    :param image: тензор формы [1, H, W] или [C, H, W]
    :return: тензор формы [3, H, W]
    """
    return image.repeat(3, 1, 1)


class TransformSubset(Dataset):
    """Применяет преобразования к подмножеству исходного Fashion-MNIST.

    :param dataset: исходный Dataset без transform
    :param indices: индексы элементов подмножества
    :param transform: преобразования для изображения
    """

    def __init__(self, dataset: Dataset, indices: list[int], transform) -> None:
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        """Возвращает число примеров в подмножестве."""
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Возвращает преобразованное изображение и метку.

        :param index: индекс внутри подмножества
        :return: пара (изображение, целочисленная метка)
        """
        image, label = self.dataset[self.indices[index]]
        return self.transform(image), label


def build_transforms(config: ExperimentConfig, pretrained: bool = False):
    """Создаёт train и validation transforms для выбранной стратегии.

    Для scratch используется статистика train Fashion-MNIST. Для ImageNet
    pretrained-моделей используется ImageNet normalization; grayscale
    переводится в три канала и масштабируется до 64x64 для снижения затрат.

    :param config: конфигурация эксперимента
    :param pretrained: использовать ли ImageNet normalization
    :return: пара train/validation transforms
    """
    image_size = config.image_size
    is_torchvision_model = config.architecture in {"resnet18", "mobilenet_v3_small"}
    if is_torchvision_model:
        channels = [transforms.Lambda(repeat_channels)]
        if pretrained:
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        else:
            # Для scratch трёхкратный grayscale канал использует статистику Fashion-MNIST.
            mean, std = (0.2860, 0.2860, 0.2860), (0.3530, 0.3530, 0.3530)
    else:
        mean, std = (0.2860,), (0.3530,)
        channels = []

    resize = [] if image_size == 28 else [transforms.Resize((image_size, image_size))]
    normalize = transforms.Normalize(mean, std)
    aug = []
    if config.augmentation in {"basic", "strong"}:
        aug.extend([transforms.RandomCrop(28, padding=2), transforms.RandomHorizontalFlip(p=0.5)])
    if config.augmentation == "strong":
        aug.append(transforms.RandomAffine(degrees=10, translate=(0.08, 0.08)))

    train_transform = transforms.Compose(
        [transforms.ToTensor(), *aug, *channels, *resize, normalize]
    )
    val_transform = transforms.Compose(
        [transforms.ToTensor(), *channels, *resize, normalize]
    )
    return train_transform, val_transform


def make_dataloaders(
    config: ExperimentConfig,
    data_dir: Path = DATA_DIR,
    download: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Строит stratified train/validation loaders и официальный test loader.

    :param config: параметры эксперимента
    :param data_dir: каталог Fashion-MNIST; по умолчанию относительно проекта
    :param download: разрешить torchvision загрузить датасет при отсутствии
    :return: train loader, validation loader, test loader, имена классов
    """
    raw_train = datasets.FashionMNIST(root=str(data_dir), train=True, download=download)
    raw_test = datasets.FashionMNIST(root=str(data_dir), train=False, download=download)
    labels = np.asarray(raw_train.targets)
    indices = np.arange(len(raw_train))
    train_indices, val_indices = train_test_split(
        indices, test_size=0.1, random_state=config.seed, stratify=labels
    )
    if config.max_train_samples is not None:
        rng = np.random.default_rng(config.seed)
        train_indices = rng.choice(train_indices, min(config.max_train_samples, len(train_indices)), replace=False)
    if config.max_val_samples is not None:
        rng = np.random.default_rng(config.seed + 1)
        val_indices = rng.choice(val_indices, min(config.max_val_samples, len(val_indices)), replace=False)

    train_transform, val_transform = build_transforms(config, config.pretrained)
    train_dataset = TransformSubset(raw_train, train_indices.tolist(), train_transform)
    val_dataset = TransformSubset(raw_train, val_indices.tolist(), val_transform)
    test_dataset = TransformSubset(raw_test, np.arange(len(raw_test)).tolist(), val_transform)
    use_pin_memory = torch.cuda.is_available()
    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": use_pin_memory,
    }
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(val_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common),
        CLASS_NAMES,
    )
