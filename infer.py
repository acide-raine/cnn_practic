from pathlib import Path

import pandas as pd
from ultralytics import YOLO
from src.config import PLATE_RE

def predict_boxes(
    model: YOLO,
    val_dir: Path,
    imgsz: int = 640,
    iou: float = 0.5,
    min_conf: float = 0.05
) -> dict[str, pd.DataFrame]:
    """
    Предсказания PyTorch YOLO (.pt) для validation-выборки.

    :param model: YOLO – обученная модель .pt
    :param val_dir: Path – директория с images/ и labels/
    :param imgsz: int – размер входа
    :param iou: float – порог IoU для NMS
    :param min_conf: float – минимальный confidence

    :return: dict[str, pd.DataFrame] – предсказания по изображениям
    """

    img_dir = val_dir / "images" if (val_dir / "images").exists() else val_dir

    img_paths = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    results = model.predict(
        source=[str(p) for p in img_paths],
        imgsz=imgsz,
        conf=min_conf,
        iou=iou,
        agnostic_nms=True,
        verbose=False
    )

    out = {}

    for path, r in zip(img_paths, results):
        boxes = r.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)

        out[path.stem] = pd.DataFrame({
            "cx": (xyxy[:, 0] + xyxy[:, 2]) / 2,
            "x1": xyxy[:, 0],
            "y1": xyxy[:, 1],
            "x2": xyxy[:, 2],
            "y2": xyxy[:, 3],
            "name": [model.names[c] for c in classes],
            "conf": boxes.conf.cpu().numpy()
        })

    return out


def decode_plate(boxes: pd.DataFrame, conf_thr: float) -> tuple[str, float]:
    '''

    Декодер строки номера.
    Оставляет боксы с confidence не ниже порога, сортирует их по x слева направо
    и склеивает имена классов в строку.

    :param boxes: pd.DataFrame – предсказания одной картинки из predict_boxes
           conf_thr: float – порог уверенности

    :return: кортеж (строка номера, уверенность номера),
             уверенность номера = минимальный confidence среди символов;
             если ничего не найдено, возвращает ('', 0.0)
    '''
    d = boxes[boxes.conf >= conf_thr].sort_values("cx")
    if d.empty:
        return "", 0.0
    return "".join(d.name), float(d.conf.min())


def predict_plate(model: YOLO, image_path: Path, imgsz: int = 640,
                  conf_thr: float = 0.2, iou: float = 0.5) -> tuple[str, bool, float]:
    '''

    Распознавание номера на одной картинке.
    Запускает модель, собирает строку из найденных символов (сортировка по x)
    и проверяет формат номера. Неверный формат только помечается флагом,
    строка не исправляется.

    :param model: YOLO – модель (.pt или .onnx)
           image_path: Path – путь к картинке
           imgsz: int – размер входа модели (для .onnx тот же, что при экспорте)
           conf_thr: float – порог уверенности
           iou: float – порог IoU для NMS

    :return: кортеж (строка номера, формат верный, уверенность номера);
             если ничего не найдено, возвращает ('', False, 0.0)
    '''
    boxes = predict_boxes(model, [image_path], imgsz=imgsz, iou=iou)[image_path.stem]
    plate, conf = decode_plate(boxes, conf_thr)
    return plate, bool(PLATE_RE.match(plate)), conf
