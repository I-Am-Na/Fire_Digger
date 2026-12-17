"""열화상에서 핫스팟(주변보다 뜨거운 덩어리) 찾기.

흐름: 온도 맵 -> 주변 온도(ambient) 추정 -> dT = T - ambient
      -> 임계값 -> 모폴로지 -> 연결 성분(blob) -> blob 정보
열원의 열이 주변까지 번진 화면(heat_spread)에서는 번진 덩어리를 온도 봉우리 단위로 나눈다.

나중에 YOLO, 2단계(지중/노출) 탐지기를 붙일 수 있게 탐지기를 레지스트리로 둔다.
register_detector('yolo', YoloDetector) 처럼 등록하고, 노드 파라미터
algorithm 을 바꾸면 실행 중에도 전환된다.
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np


# 열이 번진 화면에서 봉우리를 나누는 기준
PEAK_REL = 0.1                 # 봉우리 높이의 이 비율만큼은 안장보다 솟아야 한다
SPREAD_AREA_RATIO = 8.0        # 전체 넓이가 절반 높이 넓이의 이 배수를 넘으면 번진 열로 본다
TRUNK_WIDTH_FRAC = 0.095       # 열을 가로막는 나무줄기로 보고 이어 주는 최대 폭 (화면 폭 비율)
EDGE_PX = 7                    # 반 해상도에서 화면 끝으로 치는 폭
# 잘린 열(열원은 안 보이고 번진 열만 보임)을 가리는 기준
DEPTH_JUMP = 0.06              # 역깊이가 평면에서 이 비율 넘게 벗어나면 깊이가 끊긴 곳
CUT_TOP = 0.9                  # 최고 온도차의 이 비율 이상인 곳을 덩어리의 꼭대기로 본다
OCCLUDER_STEP_M = 0.3          # 이웃 깊이 차가 이보다 커야 가리는 끊김 (낙엽·자갈 요철은 무시)
CUT_FRAC = 0.1                 # 꼭대기와 그 둘레에서 깊이가 끊긴 픽셀이 이 비율을 넘으면 잘린 것
CUT_BORDER_PX = 3              # 꼭대기가 화면 끝에 이만큼 붙어도 잘린 것


@dataclass
class Blob:
    u: float            # dT 가중 중심 (픽셀)
    v: float
    peak_u: int         # 최고 온도 픽셀
    peak_v: int
    area_px: int
    peak_c: float
    peak_dt_k: float
    mean_dt_k: float
    bbox: tuple         # (x, y, w, h)
    core_mask: np.ndarray = None   # 깊이 추정용 (peak 의 절반 이상인 영역)
    score: float = None            # 학습 모델 신뢰도 (OpenCV 탐지는 None)
    source: str = 'thermal'        # 근거: 'thermal'(열화상에서 뜨거움) | 'smoke'(RGB 연기만 보임)
    heat_bbox: tuple = None        # 연기와 열원이 함께 잡히면 열원 박스 (이때 bbox 는 연기 박스)

    def to_dict(self):
        d = asdict(self)
        d.pop('core_mask', None)
        d['bbox'] = [int(x) for x in self.bbox]
        return d


def estimate_ambient(temps, valid_mask=None):
    """주변 온도 = 유효 픽셀의 중앙값. 핫스팟이 화면 절반 이하라면 강건하다."""
    vals = temps[np.isfinite(temps)] if valid_mask is None else temps[valid_mask & np.isfinite(temps)]
    if vals.size == 0:
        return float('nan')
    return float(np.median(vals))


def _components(img, level):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((img >= level).astype(np.uint8),
                                                           connectivity=8)
    return n, labels, stats


def find_heat_peaks(dt, floor, min_prominence):
    """열이 번진 화면에서 온도 봉우리를 찾는다 -> (반 해상도 온도차, [(v, u, 높이, 안장)]).

    온도 기준을 위에서 아래로 내리면서 새로 나타나는 덩어리를 봉우리로 본다. 두 봉우리가 이어지는
    온도가 안장이고, 안장보다 min_prominence(K)·PEAK_REL 이상 솟지 않은 낮은 쪽은 버린다.
    좌표는 반 해상도 기준이다.
    """
    # 풀잎 같은 작은 틈과 나무줄기(세로)로 끊긴 열을 이어, 한 열원이 둘로 보이지 않게 한다
    gap = int(dt.shape[1] * TRUNK_WIDTH_FRAC) | 1
    img = cv2.morphologyEx(dt, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
    img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    alive, peaks = [], []
    level = prev = float(img.max())
    while level > floor:
        level = max(floor, min(level * 0.93, level - 0.7))
        n, labels, stats = _components(img, level)
        owners = {}
        for p in alive:
            owners.setdefault(labels[p[0], p[1]], []).append(p)
        alive = []
        for i in range(1, n):
            if i in owners:
                first, *merged = sorted(owners[i], key=lambda p: -p[2])
                alive.append(first)
                peaks += [(*p, prev) for p in merged
                          if p[2] - prev >= max(min_prominence, PEAK_REL * p[2])]
            elif stats[i, cv2.CC_STAT_AREA] >= 8:
                x, y, w, h = stats[i, :4]
                sub = np.where(labels[y:y + h, x:x + w] == i, img[y:y + h, x:x + w], -np.inf)
                v, u = np.unravel_index(int(np.argmax(sub)), sub.shape)
                alive.append((int(v + y), int(u + x), float(sub[v, u])))
        prev = level
    return img, peaks + [(*p, floor) for p in alive]


def depth_edges(depth):
    """깊이가 끊기는 픽셀(물체 윤곽, 능선, 하늘과의 경계) 마스크. 깊이 0·무한대·nan 은 빈 곳으로 본다.

    평면의 역깊이(1/z)는 픽셀 좌표에 대해 직선이므로, 비스듬히 본 먼 지면은 끊긴 곳으로 치지 않는다.
    """
    z = np.asarray(depth, np.float32)
    ok = np.isfinite(z) & (z > 0)
    inv = np.where(ok, 1.0 / np.where(ok, z, 1.0), 0.0).astype(np.float32)
    limit = DEPTH_JUMP * np.maximum(inv, 1e-3)
    edges = np.zeros(z.shape, bool)
    edges[2:-2] |= np.abs(inv[4:] + inv[:-4] - 2 * inv[2:-2]) > limit[2:-2]
    edges[:, 2:-2] |= np.abs(inv[:, 4:] + inv[:, :-4] - 2 * inv[:, 2:-2]) > limit[:, 2:-2]
    return edges


def occluder_edges(depth):
    """depth_edges 중 깊이 차가 큰 곳만 남긴다. 낙엽처럼 자잘한 요철은 열원이나 연기 밑동을 가린 것이 아니다."""
    z = np.nan_to_num(np.asarray(depth, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    kernel = np.ones((5, 5), np.uint8)
    return depth_edges(z) & (cv2.dilate(z, kernel) - cv2.erode(z, kernel) > OCCLUDER_STEP_M)


def is_cut_off(blob, dt, edges):
    """가장 뜨거운 자리가 화면 끝이나 깊이가 끊긴 곳에 걸렸는지.

    그러면 진짜 열원은 화면 밖이나 능선·물체 뒤에 있고 번진 열만 보이는 것일 수 있어, 위치를 믿을 수
    없다. edges 는 같은 프레임의 occluder_edges 결과다.
    """
    core = blob.core_mask
    if core is None or not core.any():
        return False
    top = core & (dt >= CUT_TOP * float(dt[core].max()))
    vs, us = np.nonzero(top)
    h, w = top.shape
    if min(us.min(), vs.min(), w - 1 - us.max(), h - 1 - vs.max()) < CUT_BORDER_PX:
        return True
    around = cv2.dilate(top.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    return bool(edges[around].mean() > CUT_FRAC)


class ThresholdDetector:
    """주변 대비 온도차 임계값 + OpenCV 연결 성분.

    열원의 열이 주변 땅까지 번진 화면(thermal_model 의 heat_spread)에서는 임계값을 넘는 영역이
    넓게 이어지므로, 그런 덩어리만 온도 봉우리 단위로 나눈다.
    """

    name = 'threshold'
    needs_rgb = False

    def __init__(self, delta_threshold_k=3.0, min_area_px=30, max_area_frac=0.3,
                 morph_kernel_px=5, **_ignored):
        self.delta_threshold_k = float(delta_threshold_k)
        self.min_area_px = int(min_area_px)
        self.max_area_frac = float(max_area_frac)
        k = max(1, int(morph_kernel_px))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def detect(self, temps, valid_mask=None):
        """returns (ambient_c, dT 배열, [Blob])"""
        ambient = self._background(temps, valid_mask)
        dt = (temps - ambient).astype(np.float32)
        dt = np.nan_to_num(dt, nan=0.0, posinf=0.0, neginf=0.0)
        if valid_mask is not None:
            dt[~valid_mask] = 0.0

        mask = (dt > self.delta_threshold_k).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        max_area = self.max_area_frac * temps.shape[0] * temps.shape[1]
        blobs, spread = [], np.zeros(temps.shape, bool)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_area_px:
                continue
            region = labels == i
            if area > max_area or self._is_spread(dt, region, mask, valid_mask):
                spread |= region
            else:
                blobs.append(self._blob(temps, dt, region))
        if spread.any():
            blobs += self._peak_blobs(temps, dt, spread, max_area)
        blobs.sort(key=lambda b: b.peak_dt_k, reverse=True)
        return ambient, dt, blobs

    def _background(self, temps, valid_mask):
        """배경 온도. 화면 대부분이 데워져 중앙값이 배경보다 뜨거우면 차가운 쪽(하위 10%)을 쓴다."""
        ambient = estimate_ambient(temps, valid_mask)
        ok = np.isfinite(temps) if valid_mask is None else valid_mask & np.isfinite(temps)
        if not ok.any():
            return ambient
        cool = float(np.percentile(temps[ok], 10))
        return cool if ambient - cool > self.delta_threshold_k else ambient

    def _is_spread(self, dt, region, mask, valid_mask):
        """열이 번진 덩어리인지: 봉우리에 비해 아주 넓거나, 경계 바로 바깥도 아직 따뜻하다."""
        half = region & (dt >= 0.5 * float(dt[region].max()))
        if region.sum() > SPREAD_AREA_RATIO * half.sum():
            return True
        ring = cv2.dilate(region.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        ring &= mask == 0
        if valid_mask is not None:
            ring &= valid_mask
        return bool(ring.any()) and float(np.median(dt[ring])) >= 0.5 * self.delta_threshold_k

    def _peak_blobs(self, temps, dt, spread, max_area):
        img, peaks = find_heat_peaks(np.where(spread, dt, 0.0).astype(np.float32),
                                     self.delta_threshold_k, self.delta_threshold_k)
        h, w = dt.shape
        out = []
        for v, u, height, saddle in peaks:
            if not (EDGE_PX <= v < img.shape[0] - EDGE_PX and EDGE_PX <= u < img.shape[1] - EDGE_PX):
                continue               # 화면 밖 열원의 열이 가장자리에 걸친 것
            _, labels, stats = _components(
                img, max(saddle, min(0.7 * height, height - self.delta_threshold_k)))
            outline = stats[labels[v, u]]
            if outline[cv2.CC_STAT_AREA] * 4 > max_area:
                continue               # 솟은 곳 없이 넓고 평평하게 따뜻한 영역
            _, labels, _ = _components(img, max(saddle, 0.85 * height))
            top = cv2.resize((labels == labels[v, u]).astype(np.uint8), (w, h),
                             interpolation=cv2.INTER_NEAREST)
            region = (top > 0) & spread
            if region.sum() >= self.min_area_px:
                blob = self._blob(temps, dt, region)
                blob.bbox = tuple(int(a) * 2 for a in outline[:4])
                out.append(blob)
        return out

    @staticmethod
    def _blob(temps, dt, region):
        vs, us = np.nonzero(region)
        w = dt[vs, us]
        k = int(np.argmax(w))
        peak_dt, wsum = float(w[k]), float(w.sum())
        return Blob(
            u=float((us * w).sum() / wsum) if wsum > 0 else float(us.mean()),
            v=float((vs * w).sum() / wsum) if wsum > 0 else float(vs.mean()),
            peak_u=int(us[k]), peak_v=int(vs[k]), area_px=len(vs),
            peak_c=float(temps[vs[k], us[k]]), peak_dt_k=peak_dt, mean_dt_k=float(w.mean()),
            bbox=(int(us.min()), int(vs.min()), int(np.ptp(us)) + 1, int(np.ptp(vs)) + 1),
            core_mask=region & (dt >= 0.5 * peak_dt))


# ---------------------------------------------------------------------------
# 탐지기 레지스트리 (동적 알고리즘 전환 훅)
_DETECTORS = {'threshold': ThresholdDetector}


def register_detector(name, cls):
    """cls(**params) 로 만들 수 있고 detect(temps, valid_mask) 가
    (ambient, dt, [Blob]) 을 돌려주면 된다. needs_rgb = True 인 탐지기는
    detect(temps, valid_mask, bgr=, depth=, fx=) 로 RGB·깊이도 받는다."""
    _DETECTORS[name] = cls


def available_detectors():
    return sorted(_DETECTORS)


def make_detector(name, **params):
    if name not in _DETECTORS:
        raise KeyError(f'알 수 없는 탐지 알고리즘: {name} (가능: {available_detectors()})')
    return _DETECTORS[name](**params)
