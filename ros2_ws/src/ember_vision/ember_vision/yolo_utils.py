"""YOLO 학습 데이터 만들기와 YOLO 탐지기.

학습과 실행이 **같은 전처리**(thermal_to_yolo_input)를 쓰는 것이 핵심이다.

클래스
  0 hotspot        : 라벨이 hotspot 으로 시작 (묻힌 열원, 드러난 불씨)
  1 false_positive : rock, ash 등 햇볕·재로 뜨거워 보이는 오탐 유도물

전처리 (3채널 uint8, 열화상만 사용)
  ch0 = 주변 대비 dT, -2 ~ +20 K   (묻힌 열원처럼 약한 차이를 크게)
  ch1 = 주변 대비 dT, -2 ~ +160 K  (드러난 불씨)
  ch2 = 절대 온도, 0 ~ 60 °C        (낮/밤, 주변 온도 정보)
  주변 온도 = 유효 픽셀 중앙값 (탐지기와 같음). 무효 픽셀(하늘)은 0.
"""
import os
import re

import cv2
import numpy as np

from .detection import Blob, estimate_ambient, register_detector
from .thermal_model import ThermalParams, normalize_label

CLASS_NAMES = ['hotspot', 'false_positive']
DEFAULT_FP_LABELS = ('rock', 'ash')

DT_FINE = (-2.0, 20.0)
DT_COARSE = (-2.0, 160.0)
ABS_C = (0.0, 60.0)


def random_thermal_params(rng):
    """데이터 다양화용: 주변 온도, 낮/밤, 잡음, 기본 덮개 두께를 무작위로."""
    return ThermalParams(
        ambient_c=float(rng.uniform(5.0, 30.0)),
        time_of_day=str(rng.choice(['day', 'night'])),
        default_cover_cm=float(rng.uniform(1.0, 5.0)),
        rock_day_delta_k=float(rng.uniform(6.0, 18.0)),
        ground_variation_k=float(rng.uniform(0.4, 1.5)),
        noise_k=float(rng.uniform(0.05, 0.15)),
        seed=int(rng.integers(1 << 30)))


def class_of_label(label, fp_labels=DEFAULT_FP_LABELS):
    label = normalize_label(label)
    if label.startswith('hotspot'):
        return 0
    if label in fp_labels:
        return 1
    return None


def _scale(x, lo, hi):
    return (np.clip((x - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def thermal_to_yolo_input(temps, valid=None, ambient=None):
    temps = np.asarray(temps, np.float32)
    if ambient is None:
        ambient = estimate_ambient(temps, valid)
    if not np.isfinite(ambient):
        ambient = 15.0
    t = np.nan_to_num(temps, nan=ambient, posinf=ambient, neginf=ambient)
    dt = t - ambient
    img = np.dstack([_scale(dt, *DT_FINE), _scale(dt, *DT_COARSE), _scale(t, *ABS_C)])
    if valid is not None:
        img[~valid] = 0
    return img


def labels_from_segmentation(seg, id_to_label, temps, valid=None, min_area_px=20,
                             hot_min_dt_k=1.0, fp_min_dt_k=2.0, fp_labels=DEFAULT_FP_LABELS):
    """세그멘테이션 -> YOLO 라벨 [(cls, xc, yc, w, h)] (0~1 정규화).

    같은 클래스라도 떨어져 있으면 물체별로 나눈다. 열화상에서 거의 안 보이는 물체
    (예: 밤의 바위)는 라벨을 달지 않는다 (보이지 않는 것을 맞히라고 하면 학습이 망가짐).
    """
    seg = np.asarray(seg)
    h, w = seg.shape
    ambient = estimate_ambient(temps, valid)
    dt = np.nan_to_num(temps - ambient, nan=0.0)
    rows = []
    for idx in np.unique(seg):
        cls = class_of_label(id_to_label.get(int(idx), ''), fp_labels)
        if cls is None:
            continue
        mask = (seg == idx).astype(np.uint8)
        if valid is not None:
            mask &= valid.astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i])
            if area < min_area_px:
                continue
            peak = float(dt[lab == i].max())
            if peak < (hot_min_dt_k if cls == 0 else fp_min_dt_k):
                continue
            rows.append((cls, (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
    return rows


class DatasetWriter:
    """Ultralytics 형식: images/{train,val}/*.png, labels/{train,val}/*.txt, data.yaml.

    연속 프레임은 거의 같아서 프레임마다 무작위로 나누면 val 이 train 을 베낀 꼴이 된다.
    그래서 block_size 장씩 묶어 val_every 묶음마다 하나를 val 로 보낸다 (기본 8:2).
    """

    def __init__(self, root, block_size=10, val_every=5, prefix='f'):
        self.root = os.path.abspath(os.path.expanduser(root))
        self.block_size = int(block_size)
        self.val_every = int(val_every)
        self.prefix = prefix
        for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
            os.makedirs(os.path.join(self.root, sub), exist_ok=True)
        self.count = self._next_index()
        self.n_train = self.n_val = 0
        self.write_yaml()

    def _next_index(self):
        pat = re.compile(rf'^{re.escape(self.prefix)}(\d+)\.png$')
        best = -1
        for split in ('train', 'val'):
            for name in os.listdir(os.path.join(self.root, 'images', split)):
                m = pat.match(name)
                if m:
                    best = max(best, int(m.group(1)))
        return best + 1

    def write_yaml(self):
        names = ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASS_NAMES))
        with open(os.path.join(self.root, 'data.yaml'), 'w', encoding='utf-8') as f:
            f.write(f'# ember_vision 열화상 데이터셋 (Colab 에서는 path 를 바꿔 씀)\n'
                    f'path: {self.root}\ntrain: images/train\nval: images/val\nnames:\n{names}')

    def split_of(self, idx):
        block = idx // self.block_size
        return 'val' if block % self.val_every == self.val_every - 1 else 'train'

    def add(self, img, rows):
        idx = self.count
        split = self.split_of(idx)
        name = f'{self.prefix}{idx:06d}'
        if not cv2.imwrite(os.path.join(self.root, 'images', split, name + '.png'), img):
            raise OSError(f'이미지 저장 실패: {name}')
        with open(os.path.join(self.root, 'labels', split, name + '.txt'), 'w') as f:
            for c, x, y, w, h in rows:
                f.write(f'{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n')
        self.count += 1
        if split == 'train':
            self.n_train += 1
        else:
            self.n_val += 1
        return split, name


def boxes_to_blobs(temps, dt, boxes, hotspot_class=0):
    """[(x1, y1, x2, y2, conf, cls)] -> [Blob]. 3D 계산은 OpenCV 경로와 똑같이 쓴다."""
    h, w = temps.shape
    blobs = []
    for x1, y1, x2, y2, conf, cls in boxes:
        if int(cls) != hotspot_class:
            continue
        x1, y1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        x2, y2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        box = np.zeros((h, w), bool)
        box[y1:y2, x1:x2] = True
        d = np.where(box, dt, -np.inf)
        pv, pu = np.unravel_index(int(np.argmax(d)), d.shape)
        peak = float(dt[pv, pu])
        core = box & (dt >= 0.5 * peak) if peak > 0 else box
        vs, us = np.nonzero(core)
        wts = np.clip(dt[vs, us], 1e-3, None)
        blobs.append(Blob(
            u=float((us * wts).sum() / wts.sum()), v=float((vs * wts).sum() / wts.sum()),
            peak_u=int(pu), peak_v=int(pv), area_px=int(core.sum()),
            peak_c=float(temps[pv, pu]), peak_dt_k=peak, mean_dt_k=float(dt[core].mean()),
            bbox=(x1, y1, x2 - x1, y2 - y1), core_mask=core, score=float(conf)))
    blobs.sort(key=lambda b: b.peak_dt_k, reverse=True)
    return blobs


class YoloDetector:
    """Ultralytics YOLO 로 학습한 모델(.pt 또는 .onnx)을 쓰는 탐지기."""

    name = 'yolo'

    def __init__(self, yolo_model='', yolo_conf=0.35, yolo_imgsz=640, yolo_device='',
                 **_ignored):
        if not yolo_model:
            raise ValueError('yolo_model 파라미터에 학습한 모델 경로(.pt/.onnx)를 주세요')
        path = os.path.expanduser(yolo_model)
        if not os.path.exists(path):
            raise FileNotFoundError(f'YOLO 모델 파일이 없습니다: {path}')
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError('ultralytics 가 없습니다: pip install ultralytics') from e
        self.model = YOLO(path, task='detect')
        self.conf = float(yolo_conf)
        self.imgsz = int(yolo_imgsz)
        self.device = yolo_device or None

    def detect(self, temps, valid_mask=None):
        ambient = estimate_ambient(temps, valid_mask)
        dt = np.nan_to_num((temps - ambient).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if valid_mask is not None:
            dt[~valid_mask] = 0.0
        img = thermal_to_yolo_input(temps, valid_mask, ambient)
        r = self.model.predict(img, conf=self.conf, imgsz=self.imgsz, device=self.device,
                               verbose=False)[0]
        b = r.boxes
        boxes = [] if b is None or len(b) == 0 else np.column_stack([
            b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()]).tolist()
        return ambient, dt, boxes_to_blobs(temps, dt, boxes)


register_detector('yolo', YoloDetector)
