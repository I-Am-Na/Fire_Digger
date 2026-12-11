"""열화상에서 핫스팟(주변보다 뜨거운 덩어리) 찾기.

흐름: 온도 맵 -> 주변 온도(ambient) 추정 -> dT = T - ambient
      -> 임계값 -> 모폴로지 -> 연결 성분(blob) -> blob 정보

나중에 YOLO, 2단계(지중/노출) 탐지기를 붙일 수 있게 탐지기를 레지스트리로 둔다.
register_detector('yolo', YoloDetector) 처럼 등록하고, 노드 파라미터
algorithm 을 바꾸면 실행 중에도 전환된다.
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np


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


class ThresholdDetector:
    """주변 대비 온도차 임계값 + OpenCV 연결 성분."""

    name = 'threshold'

    def __init__(self, delta_threshold_k=3.0, min_area_px=30, max_area_frac=0.3,
                 morph_kernel_px=5, **_ignored):
        self.delta_threshold_k = float(delta_threshold_k)
        self.min_area_px = int(min_area_px)
        self.max_area_frac = float(max_area_frac)
        k = max(1, int(morph_kernel_px))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def detect(self, temps, valid_mask=None):
        """returns (ambient_c, dT 배열, [Blob])"""
        ambient = estimate_ambient(temps, valid_mask)
        dt = (temps - ambient).astype(np.float32)
        dt = np.nan_to_num(dt, nan=0.0, posinf=0.0, neginf=0.0)
        if valid_mask is not None:
            dt[~valid_mask] = 0.0

        mask = (dt > self.delta_threshold_k).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        max_area = self.max_area_frac * temps.shape[0] * temps.shape[1]
        blobs = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_area_px or area > max_area:
                continue
            region = labels == i
            d = np.where(region, dt, 0.0)
            peak_idx = np.unravel_index(int(np.argmax(d)), d.shape)
            peak_dt = float(d[peak_idx])
            vs, us = np.nonzero(region)
            w = dt[vs, us]
            wsum = float(w.sum())
            u = float((us * w).sum() / wsum) if wsum > 0 else float(us.mean())
            v = float((vs * w).sum() / wsum) if wsum > 0 else float(vs.mean())
            core = region & (dt >= 0.5 * peak_dt)
            blobs.append(Blob(
                u=u, v=v, peak_u=int(peak_idx[1]), peak_v=int(peak_idx[0]),
                area_px=area, peak_c=float(temps[peak_idx]), peak_dt_k=peak_dt,
                mean_dt_k=float(w.mean()),
                bbox=(int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                      int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])),
                core_mask=core,
            ))
        blobs.sort(key=lambda b: b.peak_dt_k, reverse=True)
        return ambient, dt, blobs


# ---------------------------------------------------------------------------
# 탐지기 레지스트리 (동적 알고리즘 전환 훅)
_DETECTORS = {'threshold': ThresholdDetector}


def register_detector(name, cls):
    """cls(**params) 로 만들 수 있고 detect(temps, valid_mask) 가
    (ambient, dt, [Blob]) 을 돌려주면 된다."""
    _DETECTORS[name] = cls


def available_detectors():
    return sorted(_DETECTORS)


def make_detector(name, **params):
    if name not in _DETECTORS:
        raise KeyError(f'알 수 없는 탐지 알고리즘: {name} (가능: {available_detectors()})')
    return _DETECTORS[name](**params)
