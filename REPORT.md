# Отчёт: Fashion-MNIST train/validation pipeline

## 1. Задача и окружение

Задача — классификация изображений Fashion-MNIST на 10 классов. Каждый пример — grayscale изображение 28×28. Pipeline проверен на Python 3.13.5, PyTorch 2.13.0, torchvision 0.28.0 на MacBook Air M1 через MPS. Выбор устройства в `get_device()` выполняется в порядке CUDA → MPS → CPU; полный набор экспериментов был выполнен на `mps`.

## 2. Поток данных

```text
FashionMNIST train (60 000)
    → stratified split train/validation (90/10, seed=42)
    → train augmentation / validation transforms
    → DataLoader (num_workers=0; pin_memory=False для MPS)
    → model.to(device), images/labels.to(device)
    → forward → CrossEntropyLoss
    → optimizer.zero_grad → backward → optimizer.step
    → validation в eval/no_grad
    → loss, accuracy, macro-F1, confusion matrix
    → checkpoint лучшей validation macro-F1 + JSON history
```

Официальный test DataLoader создаётся отдельно, но не используется при выборе моделей или гиперпараметров. Test-оценка в проведённом сравнении не выполнялась.

## 3. Модули и ключевые решения

| Путь | Назначение |
|---|---|
| `configs.py` | `ExperimentConfig`, шесть экспериментальных конфигураций, каталоги проекта на `pathlib`. |
| `src/data.py` | torchvision Fashion-MNIST, stratified train/validation split, transforms и DataLoaders. |
| `src/models.py` | CNN-baseline, ResNet18, MobileNetV3-Small, настройка замороженных/обучаемых слоёв. |
| `src/train.py` | Ручные train/validation циклы, optimizer/scheduler, early stopping и выбор checkpoint. |
| `src/metrics.py` | Accuracy, macro-F1, confusion matrix. |
| `src/utils.py` | Seed, выбор device, checkpoint и JSON. |
| `src/viz.py` | Кривые обучения и confusion matrix. |
| `notebooks/eda.ipynb` | Минимальный EDA Fashion-MNIST. |
| `notebooks/experiments.ipynb` | Запуск экспериментов и сводная таблица. |
| `notebooks/check_inference.ipynb` | Проверка восстановления checkpoint и совпадения logits. |

Для модели с нуля используется нормализация Fashion-MNIST: mean `0.2860`, std `0.3530`. Для pretrained — ImageNet mean/std. ResNet18 и MobileNetV3-Small получают 3-канальное изображение: grayscale тензор повторяется по каналам, torchvision варианты используют размер 64×64. Это меньше стандартных 224×224 и снижает затраты на M1 Air. CNN-baseline работает с исходным 28×28 grayscale. MobileNetV3-Small выбрана как компактная альтернатива ResNet18.

Базовая аугментация train: RandomCrop с небольшим padding и RandomHorizontalFlip; validation использует только преобразование размера/каналов и нормализацию. На MPS используется `num_workers=0`, `pin_memory=False`. `PYTORCH_ENABLE_MPS_FALLBACK=1` задаётся через `setdefault` в `src/utils.py`; для надёжного включения fallback до импорта torch переменную можно также выставить в окружении.

Типичные ошибки device: модель и batch на разных устройствах или labels оставлены на CPU приводят к `RuntimeError` при forward/loss; checkpoint без `map_location` может не загрузиться на машине без исходного accelerator; созданные в loss/metric тензоры без `device` могут вызвать device mismatch. В цикле оба batch-тензора явно передаются на выбранный device, а метрики вычисляются над CPU-списками.

## 4. Конфигурации и эксперименты

Все эксперименты использовали seed 42, Adam, weight decay `1e-4`, cosine scheduler, базовые аугментации, максимум 5 эпох и отбор лучшего checkpoint по validation macro-F1 с patience=3.

1. `baseline_cnn`: собственная небольшая CNN, обучение с нуля, 28×28.
2. `resnet18_scratch`: ResNet18 с `weights=None`, 64×64.
3. `resnet18_features`: ImageNet-pretrained ResNet18; замороженный backbone, обучаемая голова.
4. `resnet18_layer4`: ImageNet-pretrained ResNet18; обучаемые layer4 и голова.
5. `mobilenet_scratch`: MobileNetV3-Small с нуля, 64×64.
6. `mobilenet_finetune`: ImageNet-pretrained MobileNetV3-Small; частичный fine-tuning.

Pretrained запуски использовали веса torchvision `ResNet18_Weights.DEFAULT` и `MobileNet_V3_Small_Weights.DEFAULT`. Они скачиваются при первом запуске в стандартный PyTorch cache. В фактическом notebook выводе MobileNetV3-Small вес `mobilenet_v3_small-047dcff4.pth` скачан (9.83 MB); скачанные веса используются из кэша далее.

## 5. Метрики и результаты

Таблица ниже отражает фактический полный прогон в `notebooks/experiments.ipynb`. Метрики — на validation split, 6 000 примеров; официальная test выборка не использовалась.

| Модель | Инициализация / стратегия | Optimizer, lr, wd, scheduler, aug, размер | Лучший epoch | Val accuracy | Val macro-F1 | сек/эпоху | Комментарий |
|---|---|---|---:|---:|---:|---:|---|
| ResNet18 | С нуля | Adam, 0.001, 0.0001, cosine, basic, 64 | 5 | 0.9307 | 0.9309 | 104.58 | Лучший macro-F1 в серии; высокая цена обучения. |
| ResNet18 | ImageNet, fine-tuning layer4 + head | Adam, 0.0001, 0.0001, cosine, basic, 64 | 5 | 0.9197 | 0.9194 | 60.76 | Лучше feature extraction, быстрее scratch. |
| MobileNetV3-Small | С нуля | Adam, 0.001, 0.0001, cosine, basic, 64 | 5 | 0.9068 | 0.9068 | 119.87 | Хорошая accuracy, но в данном запуске не быстрее ResNet. |
| CNN baseline | С нуля | Adam, 0.001, 0.0001, cosine, basic, 28 | 5 | 0.8707 | 0.8674 | 17.09 | Самая быстрая эпоха и надёжная нижняя граница. |
| MobileNetV3-Small | ImageNet, fine-tuning | Adam, 0.0001, 0.0001, cosine, basic, 64 | 5 | 0.8163 | 0.8148 | 66.79 | В этой настройке заметно уступил обучению с нуля. |
| ResNet18 | ImageNet, feature extraction | Adam, 0.001, 0.0001, cosine, basic, 64 | 4 | 0.7998 | 0.7999 | 45.30 | Ранняя остановка; замороженные признаки дали худший результат серии. |

Файлы: `outputs/results.csv`, `outputs/histories/*.json`, `outputs/figures/*_curves.png`, `outputs/figures/*_confusion.png`. Кривые и confusion matrix строятся из фактических результатов экспериментов.

### Интерпретация результатов

В этом прогоне лучший validation результат у ResNet18 с нуля (macro-F1 `0.9309`), немного выше ResNet18 fine-tuning (`0.9194`). Transfer learning здесь не обеспечил лучшей метрики: feature extraction оказался слабее, а частичный fine-tuning ResNet приблизился к scratch при меньшем времени эпохи. Для MobileNetV3-Small fine-tuning pretrained-весов также не помог относительно scratch. Возможные причины — малый grayscale домен и отличия Fashion-MNIST от ImageNet, а также короткий бюджет обучения.

Сравнение архитектур и стратегий не полностью изолирует влияние каждого фактора: у моделей разные входные размеры, learning rates и число параметров, а все запуски ограничены пятью эпохами. Результаты характеризуют именно эти конфигурации, а не универсальное превосходство scratch или transfer learning.

Проверить в confusion matrix наиболее частые ошибки между близкими категориями верхней одежды, в частности Shirt, T-shirt/top, Pullover и Coat. До просмотра/подсчёта матрицы эти пары — гипотеза, а не утверждение. Примеры неправильных предсказаний можно исследовать в ноутбуке по validation Dataset и logits лучшего checkpoint.

## 6. Сохранение и загрузка модели

`fit()` сохраняет state_dict лучшей по validation macro-F1 эпохи, конфигурацию, имя архитектуры, номер эпохи, метрики и названия классов в `outputs/checkpoints/<experiment>.pt`. Загрузка использует `map_location`; в `notebooks/check_inference.ipynb` создаётся новая модель, вызывается `load_state_dict`, затем сравниваются logits на фиксированном validation batch через `torch.allclose`.

При реализации smoke-run checkpoint `smoke_mps.pt` был загружен повторно с `map_location='cpu'`; logits двух копий модели совпали. Полный прогон notebook также создал checkpoints для всех шести конфигураций.

## 7. Каталог функций и классов

| Модуль | Функция/класс | Назначение | Основные аргументы | Что возвращает |
|---|---|---|---|---|
| `configs.py` | `ExperimentConfig` | Конфигурация эксперимента | architecture, strategy, optimizer, lr, augmentation… | dataclass |
| `src/data.py` | `TransformSubset` | Transform поверх выбранных Dataset индексов | dataset, indices, transform | Dataset |
| `src/data.py` | `build_transforms` | Train/validation преобразования | config, pretrained | пара transforms |
| `src/data.py` | `make_dataloaders` | Создание train/val/test loaders | config, data_dir, download | loaders и class names |
| `src/models.py` | `BaselineCNN` | Небольшая CNN нижней границы | num_classes | модель logits |
| `src/models.py` | `set_trainable` | Заморозка backbone или частичный fine-tuning | model, strategy, architecture | число обучаемых параметров |
| `src/models.py` | `build_model` | Создание архитектуры и головы | architecture, pretrained, strategy | модель и число обучаемых параметров |
| `src/metrics.py` | `classification_metrics` | Accuracy, macro-F1, confusion matrix | targets, predictions, num_classes | словарь метрик |
| `src/metrics.py` | `logits_to_predictions` | logits → class ids | logits | список предсказаний |
| `src/train.py` | `train_one_epoch` | Обучение одной эпохи | model, loader, criterion, optimizer, device | loss и accuracy |
| `src/train.py` | `validate` | Валидация без градиентов | model, loader, criterion, device | loss, метрики, targets, predictions |
| `src/train.py` | `build_optimizer` | Выбор Adam/AdamW/SGD | config, model | optimizer |
| `src/train.py` | `fit` | Полный цикл, scheduler, early stopping, checkpoint | model, loaders, config, device, class_names | история и лучшие метрики |
| `src/utils.py` | `get_device` | CUDA → MPS → CPU | — | `torch.device` |
| `src/utils.py` | `set_seed` | Фиксация random/NumPy/PyTorch seed | seed | — |
| `src/utils.py` | `save_checkpoint` | Сохранение весов и metadata | model, config, epoch, metrics, classes, path | — |
| `src/utils.py` | `save_json` | Сохранение истории/метаданных | data, path | — |
| `src/viz.py` | `plot_history` | Кривые loss и accuracy | history, path | PNG |
| `src/viz.py` | `plot_confusion_matrix` | Матрица ошибок | matrix, class_names, path | PNG |

## 8. Выводы, ограничения и следующие шаги

### Выводы (ЧЕРНОВИК — переписать своими словами)

## 8. Выводы, ограничения и следующие шаги

### Выводы

**Какая модель лучше?** По validation macro-F1 лидирует ResNet18, обученная с нуля: 0.9309 (accuracy 0.9307). Это и самая дорогая из точных моделей: 104.58 с на эпоху. ResNet18 с fine-tuning layer4 даёт 0.9194 при 60.76 с на эпоху. Она уступает лидеру 0.0115 по macro-F1, но эпоха у неё примерно на 42% быстрее. Baseline CNN (0.8674, 17.09 с на эпоху) на 0.0635 хуже лидера по macro-F1, зато эпоха примерно в 6 раз быстрее. Выбор модели зависит от того, что важнее: максимум качества или стоимость обучения.

**Помог ли transfer learning?** В проверенных конфигурациях нет.

- У ResNet18 частичный fine-tuning (0.9194) оказался близок к обучению с нуля (0.9309), а feature extraction с замороженным backbone дал худший результат серии (0.7999).
- У MobileNetV3-Small fine-tuning (0.8148) заметно уступил обучению с нуля (0.9068).

Возможные причины: Fashion-MNIST сильно отличается от ImageNet (маленькие grayscale-изображения, повторённые на три канала) и бюджет обучения очень короткий.

**Какие настройки повлияли?** Разницу нельзя приписать одной настройке. Между запусками различаются архитектура, размер входа (28 или 64), стратегия обучения и lr (0.001 у запусков с нуля и feature extraction, 0.0001 у fine-tuning). Поэтому вывод «transfer learning хуже» нельзя считать доказанным: он смешан с влиянием lr.

**Какие классы модель чаще путает?** Пары: coat - shirt,  pullower - shirt, shirt - t-shirt/top

**Что попробовать дальше?** См. список ниже.

### Ограничения

- Результаты получены на одном seed (42), без оценки разброса. Разницу в 0.01 по macro-F1 нельзя считать надёжной.
- Обучение короткое: максимум 5 эпох. У пяти из шести запусков лучшей была последняя эпоха, то есть модели, скорее всего, не сошлись. Это особенно касается MobileNet и fine-tuning.
- Сравнение не изолирует факторы: разные размеры входа, lr и числа параметров (см. выше).
- Время эпохи зависит от M1 Air (нагрев, нагрузка) и от MPS. То, что MobileNet с нуля (119.87 с) оказалась медленнее ResNet18, не означает, что она медленнее в целом: на других устройствах результат может отличаться.
- Метрики посчитаны только на validation (6 000 примеров). Официальная test-выборка не использовалась, поэтому обобщающую способность выбранной модели пока не оценить.

## 9. Воспроизведение

В окружении проекта зависимости зафиксированы в `requirements.txt` точными версиями, соответствующими проведённому запуску. Установка и открытие ноутбуков из корня проекта:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Сначала запустите `notebooks/eda.ipynb`, затем `notebooks/experiments.ipynb`. В ноутбуке доступны полный запуск и короткий smoke-режим. Первый запуск загрузит Fashion-MNIST в `data/`; ImageNet pretrained checkpoints скачиваются torchvision при необходимости и кэшируются в стандартном torch cache. Затем запустите `notebooks/check_inference.ipynb` для проверки checkpoint.

В измеренном полном прогоне эпоха заняла от 17.09 сек (baseline) до 119.87 сек (MobileNet с нуля); с учётом 4–5 эпох на модель и загрузки весов вся серия выполняется существенно дольше одной эпохи. Фактические времена по каждой конфигурации приведены в таблице; они зависят от нагрузки, охлаждения и состояния M1 Air.
