"""Функции визуализации истории и ошибок классификации."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_history(history: list[dict], path: Path) -> None:
    """Сохраняет кривые loss и validation accuracy.

    :param history: список записей эпох
    :param path: выходной путь изображения
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [item["epoch"] for item in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [item["train_loss"] for item in history], label="train")
    axes[0].plot(epochs, [item["val_loss"] for item in history], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [item["val_accuracy"] for item in history], marker="o")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylim=(0, 1))
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(matrix: list[list[int]], class_names: list[str], path: Path) -> None:
    """Сохраняет confusion matrix для validation.

    :param matrix: confusion matrix, строки — true, столбцы — predicted
    :param class_names: имена классов
    :param path: выходной путь изображения
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(values, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
             xticklabels=class_names, yticklabels=class_names,
             xlabel="Predicted", ylabel="True", title="Validation confusion matrix")
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
