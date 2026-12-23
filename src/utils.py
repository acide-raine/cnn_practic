"""Утилиты устройства, воспроизводимости и сохранения.

Важно: PYTORCH_ENABLE_MPS_FALLBACK=1 должен быть установлен ДО первого импорта torch.
Для надёжного включения запускайте: PYTORCH_ENABLE_MPS_FALLBACK=1 jupyter lab
или задайте переменную в первой ячейке ноутбука до `import torch`.
"""

import json
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from configs import CHECKPOINTS_DIR, HISTORIES_DIR


def get_device() -> torch.device:
    """Выбирает лучшее доступное устройство в порядке CUDA, MPS, CPU.

    :return: доступное устройство PyTorch
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Фиксирует генераторы случайных чисел Python, NumPy и PyTorch.

    :param seed: начальное значение генераторов
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_output_dirs() -> None:
    """Создаёт каталоги результатов, если они ещё не существуют."""
    for path in (CHECKPOINTS_DIR, HISTORIES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    model: torch.nn.Module,
    config: dict,
    epoch: int,
    val_metrics: dict,
    class_names: list[str],
    path: Path,
) -> None:
    """Сохраняет лучший state_dict и метаданные запуска.

    :param model: обученная модель
    :param config: конфигурация запуска
    :param epoch: номер лучшей эпохи, начиная с 1
    :param val_metrics: метрики validation
    :param class_names: имена классов в индексном порядке
    :param path: путь к файлу чекпойнта
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "config": config,
            "architecture": config["architecture"],
            "epoch": epoch,
            "val_metrics": val_metrics,
            "class_names": class_names,
        },
        path,
    )


def save_json(data: dict | list, path: Path) -> None:
    """Записывает результаты в JSON с поддержкой numpy-типов.

    :param data: сериализуемые данные
    :param path: путь выходного JSON
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(value):
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Неподдерживаемый тип JSON: {type(value).__name__}")

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=convert), encoding="utf-8")
