"""Ручной train/validation loop с отбором лучшего checkpoint."""

import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam, SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from configs import CHECKPOINTS_DIR, HISTORIES_DIR, ExperimentConfig
from src.metrics import classification_metrics, logits_to_predictions
from src.utils import ensure_output_dirs, save_checkpoint, save_json


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Обучает модель одну эпоху и возвращает средние loss и accuracy.

    :param model: модель на выбранном устройстве
    :param loader: train DataLoader
    :param criterion: функция потерь
    :param optimizer: оптимизатор обучаемых параметров
    :param device: устройство вычислений
    :return: средний loss и accuracy эпохи
    """
    model.train()
    # Замороженные BatchNorm должны оставаться в eval режиме,
    # чтобы не обновлять running_mean/running_var.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()

    total_loss, correct, total = 0.0, 0, 0
    progress = tqdm(loader, desc="train", leave=False)
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        # Forward и loss строят граф градиентов; обнуляем старые градиенты,
        # вычисляем новые через backward и обновляем веса ровно один раз.
        logits = model(images)
        loss = criterion(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        batch_loss = loss.item()
        total_loss += batch_loss * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size
        progress.set_postfix(loss=f"{batch_loss:.3f}")
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict, list[int], list[int]]:
    """Вычисляет validation loss, метрики и массивы меток.

    :param model: обученная модель
    :param loader: validation DataLoader
    :param criterion: функция потерь
    :param device: устройство вычислений
    :return: средний loss, словарь метрик, targets, predictions
    """
    model.eval()
    total_loss, total = 0.0, 0
    targets, predictions = [], []
    for images, labels in tqdm(loader, desc="val", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total += batch_size
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(logits_to_predictions(logits))
    metrics = classification_metrics(targets, predictions)
    return total_loss / max(total, 1), metrics, targets, predictions


def build_optimizer(config: ExperimentConfig, model: nn.Module):
    """Создаёт оптимизатор только для параметров с requires_grad=True.

    :param config: настройки оптимизации
    :param model: обучаемая модель
    :return: объект torch optimizer
    """
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if config.optimizer.lower() == "adam":
        return Adam(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    if config.optimizer.lower() == "adamw":
        return AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    if config.optimizer.lower() == "sgd":
        return SGD(parameters, lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay)
    raise ValueError(f"Неизвестный оптимизатор: {config.optimizer}")


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: ExperimentConfig,
    device: torch.device,
    class_names: list[str],
    checkpoint_path: Path | None = None,
) -> dict:
    """Обучает модель, сохраняет лучший по validation macro-F1 чекпойнт.

    :param model: уже созданная модель
    :param train_loader: train DataLoader
    :param val_loader: validation DataLoader
    :param config: конфигурация эксперимента
    :param device: устройство вычислений
    :param class_names: названия классов
    :param checkpoint_path: необязательный путь checkpoint
    :return: история обучения и метрики лучшей эпохи
    """
    ensure_output_dirs()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(config, model)
    if config.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)
    elif config.scheduler == "step":
        scheduler = StepLR(optimizer, step_size=max(config.epochs // 3, 1), gamma=0.3)
    elif config.scheduler == "none":
        scheduler = None
    else:
        raise ValueError(f"Неизвестный scheduler: {config.scheduler}")

    checkpoint_path = checkpoint_path or (CHECKPOINTS_DIR / f"{config.name}.pt")
    history = []
    best_f1, best_epoch, stale_epochs = -1.0, 0, 0
    best_metrics = {}
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics, _, _ = validate(model, val_loader, criterion, device)
        # LR для логирования — тот, которым обучали текущую эпоху.
        current_lr = optimizer.param_groups[0]["lr"]
        # Scheduler обновляется после завершения эпохи, следующий epoch использует новый LR.
        if scheduler is not None:
            scheduler.step()
        elapsed = time.perf_counter() - start
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": current_lr,
            "epoch_seconds": elapsed,
        }
        history.append(record)
        tqdm.write(
            f"{config.name} | {epoch}/{config.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={record['val_accuracy']:.4f} val_f1={record['val_macro_f1']:.4f} "
            f"time={elapsed:.1f}s"
        )
        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, stale_epochs = val_metrics["macro_f1"], epoch, 0
            best_metrics = {key: value for key, value in val_metrics.items()}
            save_checkpoint(model, config.to_dict(), epoch, best_metrics, class_names, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    result = {
        "name": config.name,
        "config": config.to_dict(),
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history": history,
        "checkpoint": str(checkpoint_path),
        "device": str(device),
    }
    save_json(result, HISTORIES_DIR / f"{config.name}.json")
    return result
