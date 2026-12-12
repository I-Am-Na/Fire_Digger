"""가상 열화상 모델: 시맨틱 라벨 -> 지표 온도(°C).

라벨 규칙 (대소문자 무시, 쉼표로 여러 라벨이 붙으면 첫 번째 사용)
  hotspot            : 묻힌 열원, 덮개 두께 = default_cover_cm
  hotspot_<d>cm      : 묻힌 열원, 덮개 두께 d cm (예: hotspot_3cm, hotspot_1.5cm)
  hotspot_exposed    : 덮개 없이 드러난 불씨
  rock               : 낮(day)에는 햇볕으로 데워져 오탐 원인, 밤(night)에는 거의 주변 온도
  그 밖의 라벨        : fixed_deltas 에 있으면 그 값, 없으면 0 K (주변 온도)

묻힌 열원의 지표 온도차는 조사 보고서 값(1 cm -> 약 21 K, 5 cm -> 약 5 K)에
지수 함수 dT = A * exp(-d / L) 을 맞춘 것이다. (A ≈ 30.1 K, L ≈ 2.79 cm)
"""
import math
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

_HOTSPOT_RE = re.compile(r'^hotspot(?:_(\d+(?:\.\d+)?)cm)?$')
_CLASS_TOKEN_RE = re.compile(r'(?:^|[\s;])class:([^\s;]+)', re.IGNORECASE)

# 1 cm -> 21 K, 5 cm -> 5 K 를 지나는 지수 곡선
BURIED_L_CM = 4.0 / math.log(21.0 / 5.0)
BURIED_A_K = 21.0 * math.exp(1.0 / BURIED_L_CM)


def buried_surface_delta(cover_cm, a_k=BURIED_A_K, l_cm=BURIED_L_CM):
    """덮개 두께(cm)에 따른 지표 온도차(K)."""
    return float(a_k * math.exp(-max(cover_cm, 0.0) / l_cm))


def parse_semantic_labels(json_obj):
    """Isaac Sim semantic_labels JSON -> {id(int): label(str)}.

    형식 예: {"0": {"class": "BACKGROUND"}, "2": {"class": "hotspot_3cm"},
             "4": "temperature:314 class:exposed_ember", "time_stamp": {...}}
    값이 다중 라벨 문자열("k:v k:v")이거나 단일 문자열인 경우도 받아준다.
    """
    out = {}
    for k, v in json_obj.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue  # "time_stamp" 등
        if isinstance(v, dict):
            label = v.get('class', '')
        else:
            label = str(v)
        out[idx] = normalize_label(label)
    return out


def normalize_label(label):
    text = str(label).strip()
    m = _CLASS_TOKEN_RE.search(text)
    if m:
        text = m.group(1)
    return text.split(',')[0].strip().lower()


@dataclass
class ThermalParams:
    ambient_c: float = 15.0
    time_of_day: str = 'night'          # 'day' | 'night'
    default_cover_cm: float = 3.0
    exposed_delta_k: float = 150.0      # 드러난 불씨 표면 온도차 (기존 hotspot_exposed)
    spec_exposed_delta_k: float = 265.0  # INTERFACE_SPEC 2.2: exposed_ember 220~380°C (ambient 15°C 기준 ~280°C)
    spec_buried_delta_k: float = 60.0    # INTERFACE_SPEC 2.2: buried_ember_zone 55~95°C (ambient 15°C 기준 ~75°C)
    rock_day_delta_k: float = 12.0      # 햇볕 받은 바위 (오탐 유도)
    rock_night_delta_k: float = 1.0
    ground_variation_k: float = 0.8     # 지면 불균일 (저주파)
    noise_k: float = 0.08               # 센서 잡음 (NETD 수준)
    blur_px_per_cm: float = 3.0         # 깊을수록 열이 퍼져 흐려짐
    min_blur_px: float = 1.5
    fixed_deltas: dict = field(default_factory=dict)   # {'ash': 3.0, ...}
    dug_all: bool = False               # True 면 모든 묻힌 열원이 드러난 상태
    dug_labels: set = field(default_factory=set)
    seed: int = 0


@dataclass
class LabelRule:
    kind: str        # 'buried' | 'exposed' | 'fixed'
    delta_k: float
    blur_px: float


class ThermalSimulator:
    def __init__(self, params: ThermalParams):
        self.p = params
        self._rng = np.random.default_rng(params.seed)
        self._texture = None

    # ------------------------------------------------------------------
    def rule_for(self, label):
        p = self.p
        label = normalize_label(label)
        m = _HOTSPOT_RE.match(label)
        if m:
            cover = float(m.group(1)) if m.group(1) else p.default_cover_cm
            if p.dug_all or label in p.dug_labels:
                return LabelRule('exposed', p.exposed_delta_k, p.min_blur_px)
            blur = max(p.min_blur_px, p.blur_px_per_cm * cover)
            return LabelRule('buried', buried_surface_delta(cover), blur)
        if label == 'hotspot_exposed':
            return LabelRule('exposed', p.exposed_delta_k, p.min_blur_px)
        if label == 'exposed_ember':
            return LabelRule('exposed', p.spec_exposed_delta_k, p.min_blur_px)
        if label == 'buried_ember_zone':
            if p.dug_all or label in p.dug_labels:
                return LabelRule('exposed', p.spec_exposed_delta_k, p.min_blur_px)
            blur = max(p.min_blur_px, p.blur_px_per_cm * p.default_cover_cm)
            return LabelRule('buried', p.spec_buried_delta_k, blur)
        if label == 'rock':
            d = p.rock_day_delta_k if p.time_of_day == 'day' else p.rock_night_delta_k
            return LabelRule('fixed', d, 1.0)
        return LabelRule('fixed', float(p.fixed_deltas.get(label, 0.0)), 0.0)

    def _ground_texture(self, shape):
        if self._texture is None or self._texture.shape != shape:
            amp = self.p.ground_variation_k * (1.5 if self.p.time_of_day == 'day' else 1.0)
            n = self._rng.standard_normal(shape).astype(np.float32)
            sigma = max(shape) / 20.0
            n = cv2.GaussianBlur(n, (0, 0), sigma)
            n /= (np.abs(n).max() + 1e-6)
            self._texture = n * amp
        return self._texture

    def render(self, seg_ids, id_to_label, valid_mask=None):
        """seg_ids(H,W 정수) -> 온도(°C, float32).

        valid_mask: False 인 픽셀(하늘 등)은 주변 온도 - 10 K 로 둔다.
        """
        seg_ids = np.asarray(seg_ids)
        h, w = seg_ids.shape[:2]
        delta = np.zeros((h, w), np.float32)
        for idx in np.unique(seg_ids):
            label = id_to_label.get(int(idx), 'unlabelled')
            rule = self.rule_for(label)
            if rule.delta_k == 0.0:
                continue
            mask = (seg_ids == idx).astype(np.float32)
            if rule.blur_px > 0:
                layer = cv2.GaussianBlur(mask, (0, 0), rule.blur_px)
                peak = layer.max()
                if peak > 1e-6:
                    # 흐리게 해도 중심 온도는 유지 (작은 물체가 사라지지 않도록)
                    layer = layer / peak
            else:
                layer = mask
            if rule.kind == 'fixed':
                delta += layer * rule.delta_k
            else:
                # 열원끼리는 더하지 않고 큰 값을 쓴다
                delta = np.maximum(delta, layer * rule.delta_k)
        temps = self.p.ambient_c + delta + self._ground_texture((h, w))
        if self.p.noise_k > 0:
            temps += self._rng.normal(0.0, self.p.noise_k, (h, w)).astype(np.float32)
        if valid_mask is not None:
            temps = np.where(valid_mask, temps, self.p.ambient_c - 10.0)
        return temps.astype(np.float32)
