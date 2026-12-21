"""Метрики классификации без зависимости от sklearn в train loop."""

import numpy as np
import torch


def classification_metrics(targets: list[int], predictions: list[int], num_classes: int = 10) -> dict:
    """Считает accuracy, macro-F1 и confusion matrix.

    :param targets: истинные class ids
    :param predictions: предсказанные class ids
    :param num_classes: число классов
    :return: словарь метрик и матрица ошибок
    """
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        matrix[target, prediction] += 1
    true_positive = np.diag(matrix).astype(np.float64)
    precision_denominator = matrix.sum(axis=0)
    recall_denominator = matrix.sum(axis=1)
    precision = np.divide(true_positive, precision_denominator, out=np.zeros_like(true_positive), where=precision_denominator != 0)
    recall = np.divide(true_positive, recall_denominator, out=np.zeros_like(true_positive), where=recall_denominator != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) != 0)
    total = int(matrix.sum())
    return {
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
    }


def logits_to_predictions(logits: torch.Tensor) -> list[int]:
    """Переводит logits в class ids.

    :param logits: модельные выходы формы [N, C]
    :return: список предсказанных классов
    """
    return logits.argmax(dim=1).detach().cpu().tolist()
