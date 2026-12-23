"""Конфигурации воспроизводимого обучения Fashion-MNIST."""

from dataclasses import asdict, dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
HISTORIES_DIR = OUTPUTS_DIR / "histories"
FIGURES_DIR = OUTPUTS_DIR / "figures"


@dataclass(frozen=True)
class ExperimentConfig:
    """Параметры одного запуска обучения.

    :param name: уникальное имя эксперимента
    :param architecture: baseline_cnn, resnet18 или mobilenet_v3_small
    :param pretrained: использовать ImageNet-веса torchvision
    :param strategy: scratch, feature_extraction или fine_tuning
    :param epochs: максимальное число эпох
    :param batch_size: размер батча
    :param learning_rate: скорость обучения
    :param weight_decay: L2-регуляризация оптимизатора
    :param optimizer: adam или sgd
    :param scheduler: none, cosine или step
    :param augmentation: уровень аугментаций: none, basic или strong
    :param image_size: размер квадратного входа модели
    :param num_workers: число процессов DataLoader (0 безопаснее на macOS)
    :param max_train_samples: ограничение train для smoke run
    :param max_val_samples: ограничение validation для smoke run
    :param seed: seed разбиения и обучения
    :param dropout: dropout в классификаторе torchvision
    :param patience: число эпох без улучшения до остановки
    :param device_name: явно заданное устройство или auto
    """

    name: str = "baseline_cnn"
    architecture: str = "baseline_cnn"
    pretrained: bool = False
    strategy: str = "scratch"
    epochs: int = 5
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    scheduler: str = "cosine"
    augmentation: str = "basic"
    image_size: int = 28
    num_workers: int = 0
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    seed: int = 42
    dropout: float = 0.2
    patience: int = 3
    device_name: str = "auto"

    def to_dict(self) -> dict:
        """Возвращает конфигурацию в сериализуемом виде."""
        return asdict(self)


EXPERIMENTS = [
    ExperimentConfig(),
    ExperimentConfig(
        name="resnet18_scratch", architecture="resnet18", image_size=64,
        augmentation="basic", learning_rate=1e-3,
    ),
    ExperimentConfig(
        name="resnet18_features", architecture="resnet18", pretrained=True,
        strategy="feature_extraction", image_size=64, learning_rate=1e-3,
    ),
    ExperimentConfig(
        name="resnet18_layer4", architecture="resnet18", pretrained=True,
        strategy="fine_tuning", image_size=64, learning_rate=1e-4,
    ),
    ExperimentConfig(
        name="mobilenet_scratch", architecture="mobilenet_v3_small", image_size=64,
        learning_rate=1e-3,
    ),
    ExperimentConfig(
        name="mobilenet_finetune", architecture="mobilenet_v3_small",
        pretrained=True, strategy="fine_tuning", image_size=64, learning_rate=1e-4,
    ),
]
