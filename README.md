# Fashion-MNIST: PyTorch train/validation pipeline

Учебный pipeline с ручным train/validation loop, CNN-baseline, ResNet18 и MobileNetV3-Small. Выбор устройства: CUDA → MPS → CPU; на MPS `pin_memory=False` и `num_workers=0` по умолчанию.

## Установка и запуск

Из корня проекта:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Откройте `notebooks/eda.ipynb`, затем `notebooks/experiments.ipynb`. Чтобы проверить pipeline без полного обучения, установите `SMOKE = True` в experiments notebook. Первый запуск скачает Fashion-MNIST в `data/`; pretrained эксперименты дополнительно скачивают веса ResNet18 (torchvision `ResNet18_Weights.DEFAULT`) и MobileNetV3-Small (`MobileNet_V3_Small_Weights.DEFAULT`) в стандартный torch cache. Эти веса скачиваются только при отсутствии в кэше.

Пути строятся через `pathlib` относительно корня проекта. Экспериментальные результаты, чекпойнты и графики сохраняются в `outputs/`. Подробности решений и каталог API находятся в `REPORT.md`.
# cnn_practic
