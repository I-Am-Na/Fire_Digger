"""YOLO 탐지기와 열화상 YOLO 학습 데이터 만들기.

탐지기는 모델의 클래스 이름을 보고 입력을 고른다.
  smoke   : 연기 모델(best.pt). /camera/rgb 를 그대로 넣고, 열화상의 열원도 함께 찾는다.
  hotspot : 열화상 모델. 학습과 **같은 전처리**(thermal_to_yolo_input)를 쓴다.
연동: hotspot_detector_node(algorithm=yolo), dataset_recorder_node.

열화상 모델의 클래스
  0 hotspot        : 라벨이 hotspot 으로 시작 (묻힌 열원, 드러난 불씨)
  1 false_positive : rock, ash 등 햇볕·재로 뜨거워 보이는 오탐 유도물

전처리 (3채널 uint8, 열화상만 사용)
  ch0 = 주변 대비 dT, -2 ~ +20 K   (묻힌 열원처럼 약한 차이를 크게)
  ch1 = 주변 대비 dT, -2 ~ +160 K  (드러난 불씨)
  ch2 = 절대 온도, 0 ~ 60 °C        (낮/밤, 주변 온도 정보)
  주변 온도 = 유효 픽셀 중앙값 (탐지기와 같음). 무효 픽셀(하늘)은 0.
"""
import functools
import os
import re

import cv2
import numpy as np

from .detection import Blob, ThresholdDetector, estimate_ambient, occluder_edges, register_detector
from .thermal_model import ThermalParams, normalize_label

CLASS_NAMES = ['hotspot', 'false_positive']
DEFAULT_FP_LABELS = ('rock', 'ash')

MODEL_FILENAME = 'best.pt'
LABEL_BASE_M = 0.02             # 학습 라벨의 연기 기둥은 지면 2 cm 위에서 시작한다
EDGE_PX = 3                     # 박스가 화면 아래 끝에 이만큼 붙으면 밑동이 잘린 것으로 본다
MAX_PLUME_RADIUS_M = 0.5        # 박스 폭으로 추정하는 반지름의 상한, 열원을 찾는 앞뒤 거리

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


def _plume_base_pixel(box, depth, fx):
    """연기 박스 -> 연기 기둥 밑동 중심의 픽셀 (u, v). 밑동이 안 보이면 None.

    연기(Flow)는 깊이 영상에 찍히지 않아 박스 아래쪽에는 지면 깊이가 보인다. 박스 아랫변은
    기둥의 카메라 쪽 가장자리라서, 기둥 반지름(박스 폭의 절반)만큼 더 먼 지면을 찾아 올라간다.
    """
    h, w = depth.shape
    x1, y1, x2, y2 = box
    if y2 >= h - EDGE_PX:          # 밑동이 화면 아래로 잘림
        return None
    u, v = int(np.clip((x1 + x2) / 2, 0, w - 1)), int(np.clip(y2, 0, h - 1))
    front = float(depth[v, u])
    if not (np.isfinite(front) and front > 0):
        return None
    v = min(h - 1, int(round(y2 + LABEL_BASE_M * fx / front)))   # 라벨 높이만큼 내려 지면에 맞춤
    front = float(depth[v, u])
    if not (np.isfinite(front) and front > 0):                   # 내려간 자리의 깊이가 비었다
        return None
    offset = min((x2 - x1) / 2 * front / fx, MAX_PLUME_RADIUS_M)
    column = depth[max(0, int(y1)):v + 1, u][::-1]
    far = np.nonzero(np.isfinite(column) & (column >= front + offset))[0]
    return u, v - int(far[0]) if far.size else v


def _is_base_hidden(box, base, edges):
    """연기 밑동이 능선·물체 뒤에 가렸거나 연기가 화면 옆에서 잘렸는지. edges 는 occluder_edges 결과다.

    그러면 _plume_base_pixel 이 고른 자리는 연기 앞을 가린 땅이거나 기둥의 한쪽 끝이라 믿을 수 없다.
    옆에 선 물체의 윤곽에 걸리지 않게 박스 가운데 절반에서, 밑동과 그 조금 위까지만 본다.
    """
    h, w = edges.shape
    x1, y1, x2, y2 = box
    if x1 < EDGE_PX or x2 > w - EDGE_PX:
        return True
    half = max(2, int((x2 - x1) / 4))
    top = max(0, int(base[1] - 2 - 0.15 * (y2 - y1)))
    bottom = min(h, int(max(y2, base[1])) + 3)
    return bool(edges[top:bottom, max(0, base[0] - half):base[0] + half + 1].any())


def smoke_boxes_to_blobs(temps, dt, boxes, smoke_classes, depth, fx, hot_blobs):
    """연기 박스 [(x1, y1, x2, y2, conf, cls)] -> [Blob].

    hot_blobs(열화상 탐지 결과) 중 기둥 밑동 근처에 있는 것의 자리와 온도를 쓰고(source='thermal'),
    없으면 연기 기둥 밑동 지면을 위치로 쓴다(source='smoke', 잔불 의심). 밑동이 가려 있으면 위치 없이 보고한다.
    연기와 짝이 되지 않은 hot_blobs 도 뒤에 그대로 붙여, 연기 없는 열원도 함께 보고한다.
    """
    h, w = temps.shape
    blobs, paired, edges = [], set(), None
    for x1, y1, x2, y2, conf, cls in boxes:
        if int(cls) not in smoke_classes:
            continue
        bx1, by1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        bx2, by2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
        if bx2 <= bx1 or by2 <= by1:
            continue
        lower = np.zeros((h, w), bool)       # 불씨는 기둥 밑동에 있으므로 아래 절반만 본다
        lower[(by1 + by2) // 2:min(h, by2 + (by2 - by1) // 10 + 1), bx1:bx2] = True
        region = lower
        base = _plume_base_pixel((x1, y1, x2, y2), depth, fx)
        if base is not None:                 # 박스 안에 겹쳐 보이는 앞뒤의 다른 열원은 뺀다
            region = lower & (np.abs(depth - depth[base[1], base[0]]) <= MAX_PLUME_RADIUS_M)
        near = [b for b in hot_blobs if region[b.peak_v, b.peak_u]]
        source, heat_bbox = 'thermal', None
        if near:
            heat = max(near, key=lambda b: b.peak_dt_k)
            paired.add(id(heat))
            core, heat_bbox = heat.core_mask, heat.bbox
        else:
            source = 'smoke'
            core = np.zeros((h, w), bool)
            if base is not None:             # 없거나 가렸으면 빈 마스크 -> 깊이·3D 위치 없음
                edges = occluder_edges(depth) if edges is None else edges
                core[base[1], base[0]] = not _is_base_hidden((x1, y1, x2, y2), base, edges)
        # 온도를 잴 곳: 열원 > 밑동 깊이로 거른 영역 > (밑동이 능선 뒤라 다 빠졌으면) 박스 아래 절반
        measured = core if core.any() else region if region.any() else lower
        d = np.where(measured, dt, -np.inf)
        pv, pu = np.unravel_index(int(np.argmax(d)), d.shape)
        vs, us = np.nonzero(measured)
        wts = np.clip(dt[vs, us], 1e-3, None)
        blobs.append(Blob(
            u=float((us * wts).sum() / wts.sum()), v=float((vs * wts).sum() / wts.sum()),
            peak_u=int(pu), peak_v=int(pv), area_px=int((bx2 - bx1) * (by2 - by1)),
            peak_c=float(temps[pv, pu]), peak_dt_k=float(dt[pv, pu]),
            mean_dt_k=float(dt[measured].mean()), bbox=(bx1, by1, bx2 - bx1, by2 - by1),
            core_mask=core, score=float(conf), source=source, heat_bbox=heat_bbox))
    blobs.sort(key=lambda b: b.score, reverse=True)
    return blobs + [b for b in hot_blobs if id(b) not in paired]


def default_model_paths():
    """yolo_model 을 비웠을 때 찾는 위치: 설치 폴더(share), 소스 폴더."""
    paths = []
    try:
        from ament_index_python.packages import get_package_share_directory
        paths.append(os.path.join(get_package_share_directory('ember_vision'),
                                  'models', MODEL_FILENAME))
    except Exception:  # noqa: BLE001  (ROS 환경이 아니거나 아직 설치 전)
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    paths.append(os.path.join(os.path.dirname(here), MODEL_FILENAME))
    return paths


def resolve_model_path(path):
    candidates = [os.path.expanduser(path)] if path else default_model_paths()
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f'YOLO 모델 파일이 없습니다: {", ".join(candidates)}')


@functools.lru_cache(maxsize=2)
def _load_model(path):
    """모델은 한 번만 읽는다 (OpenCV <-> YOLO 를 오갈 때 다시 읽지 않도록)."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError('ultralytics 가 없습니다: pip install ultralytics') from e
    return YOLO(path, task='detect')


class YoloDetector:
    """Ultralytics YOLO 모델(.pt 또는 .onnx) 탐지기. 연기(RGB)·열화상 모델을 모두 받는다."""

    name = 'yolo'

    def __init__(self, yolo_model='', yolo_conf=0.35, yolo_imgsz=640, yolo_device='',
                 **thermal_params):
        self.conf = float(yolo_conf)
        self.imgsz = int(yolo_imgsz)
        self.device = yolo_device or None
        self.heat = ThresholdDetector(**thermal_params)     # 연기와 함께 열원도 찾는다
        self.model = _load_model(resolve_model_path(yolo_model))
        names = {int(i): str(n).strip().lower() for i, n in self.model.names.items()}
        self.smoke_classes = {i for i, n in names.items() if n == 'smoke'}
        self.needs_rgb = bool(self.smoke_classes)
        if not self.needs_rgb and names.get(0) != CLASS_NAMES[0]:
            raise ValueError(f'지원하지 않는 YOLO 모델입니다. 클래스: {list(names.values())} '
                             "(필요: 'smoke' 또는 'hotspot')")
        # 첫 추론은 느리고 장치 오류도 여기서 나므로 전환 시점에 한 번 돌려 본다
        self._predict(np.zeros((480, 640, 3), np.uint8))

    def _predict(self, img):
        r = self.model.predict(img, conf=self.conf, imgsz=self.imgsz, device=self.device,
                               verbose=False)[0]
        b = r.boxes
        return [] if b is None or len(b) == 0 else np.column_stack([
            b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()]).tolist()

    def detect(self, temps, valid_mask=None, bgr=None, depth=None, fx=None):
        """bgr, depth, fx 는 연기 모델에만 필요하다. 모두 temps 와 같은 크기여야 한다."""
        if self.needs_rgb:
            if bgr is None or depth is None or fx is None:
                raise ValueError('연기 YOLO 모델에는 RGB 영상과 깊이가 필요합니다')
            boxes = self._predict(np.ascontiguousarray(bgr))
            ambient, dt, hot = self.heat.detect(temps, valid_mask)
            return ambient, dt, smoke_boxes_to_blobs(
                temps, dt, boxes, self.smoke_classes, depth, fx, hot)
        ambient = estimate_ambient(temps, valid_mask)
        dt = np.nan_to_num((temps - ambient).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if valid_mask is not None:
            dt[~valid_mask] = 0.0
        boxes = self._predict(thermal_to_yolo_input(temps, valid_mask, ambient))
        return ambient, dt, boxes_to_blobs(temps, dt, boxes)


register_detector('yolo', YoloDetector)
