"""가상 열화상 모델: 시맨틱 라벨 -> 지표 온도(°C).

라벨 규칙 (대소문자 무시, 쉼표로 여러 라벨이 붙으면 첫 번째 사용)
  hotspot            : 묻힌 열원, 덮개 두께 = default_cover_cm
  hotspot_<d>cm      : 묻힌 열원, 덮개 두께 d cm (예: hotspot_3cm, hotspot_1.5cm)
  hotspot_exposed    : 덮개 없이 드러난 불씨
  rock               : 낮(day)에는 햇볕으로 데워져 오탐 원인, 밤(night)에는 거의 주변 온도
  그 밖의 라벨        : fixed_deltas 에 있으면 그 값, 없으면 0 K (주변 온도)

묻힌 열원의 지표 온도차는 조사 보고서 값(1 cm -> 약 21 K, 5 cm -> 약 5 K)에
지수 함수 dT = A * exp(-d / L) 을 맞춘 것이다. (A ≈ 30.1 K, L ≈ 2.79 cm)

열 확산(heat_spread, 기본 꺼짐): 열원에서 r(m) 떨어진 지면·에셋의 온도를
dT(r) = peak_dT * exp(-r / length_m) * 라벨별 흡수 계수 만큼 올린다.
time_constant_s > 0 이면 시간에 따라 서서히 퍼져 위 값까지 오른다 (heat_rise).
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


RISE_TABLE_SIZE = 1001          # heat_rise 표의 칸 수 (max_radius_m 5 m 이면 5 mm 간격)


def buried_surface_delta(cover_cm, a_k=BURIED_A_K, l_cm=BURIED_L_CM):
    """덮개 두께(cm)에 따른 지표 온도차(K)."""
    return float(a_k * math.exp(-max(cover_cm, 0.0) / l_cm))


def heat_rise(distance_m, length_m, elapsed_s, time_constant_s):
    """온도 1 인 열원에서 distance_m 떨어진 곳의 경과 시간별 온도차 (0~1).

    열 손실이 있는 1차원 열전도 dT/dt = a * d2T/dx2 - T / tau (a = length_m^2 / tau) 를
    처음에 차가웠던 바닥에 대해 푼 해다. 오래 지나면 exp(-distance_m / length_m) 과 같다.
    """
    rho = distance_m / length_m
    if elapsed_s <= 0:
        return 1.0 if rho == 0 else 0.0
    s = math.sqrt(elapsed_s / time_constant_s)
    a = rho / (2 * s)
    grow = 0.0 if a + s > 26 else math.exp(rho + math.log(max(math.erfc(a + s), 1e-300)))
    return 0.5 * (math.exp(-rho) * math.erfc(a - s) + grow)


def _rise_table(cover_m, length_m, max_radius_m, elapsed_s, time_constant_s):
    """heat_rise 표 (거리별 값, 다음 칸까지의 차이). 덮개로 약해진 만큼은 peak 에 이미 들어 있다."""
    scale = math.exp(min(cover_m / length_m, 700.0))
    value = np.array([scale * heat_rise(d + cover_m, length_m, elapsed_s, time_constant_s)
                      for d in np.linspace(0.0, max_radius_m, RISE_TABLE_SIZE)], np.float32)
    return value, np.append(np.diff(value), 0.0).astype(np.float32)


def heat_spread_delta(points, sources, length_m=1.0, max_radius_m=5.0, absorption=None,
                      elapsed_s=None, time_constant_s=0.0):
    """열원에서 퍼진 열에 의한 온도차 맵(K, float32 H×W).

    points     : 픽셀의 월드 좌표 (H×W×3, m). 좌표가 없는 픽셀(하늘)은 nan -> 0 K
    sources    : [(x, y, z, peak_dT, buried_cover_cm)]. 덮개가 있으면 buried_surface_delta 비율로 약해진다
    absorption : 열 흡수 계수 (H×W 또는 숫자). None 이면 1
    여러 열원은 더하고, max_radius_m 보다 먼 곳은 0 이다.
    elapsed_s, time_constant_s : 둘 다 있으면 열이 퍼지기 시작한 뒤 elapsed_s 초의 온도차.
                 묻힌 열원의 열은 덮개 두께만큼 더 지나와야 하므로 늦게 올라온다
    """
    points = np.asarray(points, np.float32)
    total = np.zeros(points.shape[:2], np.float32)
    tables = {}
    for x, y, z, peak, cover_cm in sources:
        peak = peak * buried_surface_delta(cover_cm) / buried_surface_delta(0.0)
        d = points - np.array([x, y, z], np.float32)
        r2 = np.einsum('...i,...i', d, d)
        near = r2 <= max_radius_m ** 2              # nan 은 False
        r = np.sqrt(r2[near])
        if elapsed_s is None or time_constant_s <= 0:
            total[near] += peak * np.exp(-r / length_m)
        else:
            # 거리만의 함수라 표를 만들어 잇는다 (픽셀마다 erfc 를 계산하지 않음)
            if cover_cm not in tables:
                tables[cover_cm] = _rise_table(cover_cm / 100, length_m, max_radius_m,
                                               elapsed_s, time_constant_s)
            value, slope = tables[cover_cm]
            pos = r * ((RISE_TABLE_SIZE - 1) / max_radius_m)
            i = pos.astype(np.int32)
            total[near] += peak * (value[i] + slope[i] * (pos - i))
    return total if absorption is None else (total * absorption).astype(np.float32)


def absorption_map(seg_ids, id_to_label, coefficients):
    """라벨별 열 흡수 계수 {'rock': 0.5, ...} -> 픽셀별 계수. 목록에 없는 라벨은 1."""
    ids, inverse = np.unique(seg_ids, return_inverse=True)
    k = [coefficients.get(normalize_label(id_to_label.get(int(i), '')), 1.0) for i in ids]
    return np.array(k, np.float32)[inverse].reshape(np.shape(seg_ids))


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
    else:
        # "exposed_ember temperature:314": class 값 뒤에 다른 semantic type 이 "k:v" 로 붙어 온다
        bare = [t for t in re.split(r'[\s;]+', text) if t and ':' not in t]
        if bare:
            text = bare[0]
    return text.split(',')[0].strip().lower()


@dataclass
class HeatSpreadParams:
    enabled: bool = False
    length_m: float = 1.0               # 이 거리마다 온도차가 1/e 로 줄어든다
    max_radius_m: float = 5.0           # 이보다 먼 곳은 영향 없음
    absorption: dict = field(default_factory=dict)     # {'rock': 0.5, ...}, 없으면 1.0
    time_constant_s: float = 0.0        # 열이 퍼지는 빠르기(초). 0 이면 이미 다 퍼진 상태

    def __post_init__(self):
        if self.length_m <= 0 or self.max_radius_m <= 0:
            raise ValueError('heat_spread.length_m, max_radius_m 은 0 보다 커야 합니다')
        if self.time_constant_s < 0:
            raise ValueError('heat_spread.time_constant_s 는 0 이상이어야 합니다')


class HeatClock:
    """열이 퍼지기 시작한 뒤 지난 시간. 끄거나 시뮬레이터 시계가 되돌아가면 0 부터 다시 센다."""

    def __init__(self):
        self.start = self.last = None

    def elapsed(self, now, active):
        if not active:
            self.start = None
            return None
        if self.start is None or now < self.last:
            self.start = now
        self.last = now
        return now - self.start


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
    heat_spread: HeatSpreadParams = field(default_factory=HeatSpreadParams)
    seed: int = 0


@dataclass
class LabelRule:
    kind: str        # 'buried' | 'exposed' | 'fixed'
    delta_k: float
    blur_px: float
    cover_cm: float = 0.0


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
            return LabelRule('buried', buried_surface_delta(cover), blur, cover)
        if label == 'hotspot_exposed':
            return LabelRule('exposed', p.exposed_delta_k, p.min_blur_px)
        if label == 'exposed_ember':
            return LabelRule('exposed', p.spec_exposed_delta_k, p.min_blur_px)
        if label == 'buried_ember_zone':
            if p.dug_all or label in p.dug_labels:
                return LabelRule('exposed', p.spec_exposed_delta_k, p.min_blur_px)
            blur = max(p.min_blur_px, p.blur_px_per_cm * p.default_cover_cm)
            return LabelRule('buried', p.spec_buried_delta_k, blur, p.default_cover_cm)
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

    def heat_sources(self, seg_ids, id_to_label, points, ground_truth=None):
        """열 확산의 열원 [(x, y, z, peak_dT, buried_cover_cm)].

        ground_truth([{'label', 'position'}])에 열원이 있으면 그 위치를 쓰고, 없으면 hot 라벨
        픽셀 덩어리마다 3D 중심을 쓴다. 불씨 여러 개가 같은 ID 를 쓰므로 덩어리로 나눈다.
        """
        found = [(g['label'], g['position']) for g in ground_truth or []
                 if self.rule_for(g['label']).kind != 'fixed']
        if not found and seg_ids is not None:
            for idx in np.unique(seg_ids):
                label = id_to_label.get(int(idx), '')
                if self.rule_for(label).kind == 'fixed':
                    continue
                mask = ((seg_ids == idx) & np.isfinite(points[..., 2])).astype(np.uint8)
                # 풀잎 등에 가려 갈라진 조각은 이어서 한 열원으로 센다
                joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
                n, comp = cv2.connectedComponents(joined, connectivity=8)
                for i in range(1, n):
                    m = (comp == i) & (mask > 0)
                    found.append((label, points[m].mean(axis=0)))
        out = []
        for label, pos in found:
            rule = self.rule_for(label)
            # 덮개 감쇠를 거친 r=0 값이 라벨의 지표 온도차와 같아지는 peak
            peak = rule.delta_k * buried_surface_delta(0.0) / buried_surface_delta(rule.cover_cm)
            out.append((*(float(v) for v in pos), peak, rule.cover_cm))
        return out

    def render(self, seg_ids, id_to_label, valid_mask=None, points=None, ground_truth=None,
               elapsed_s=None, extinguished=None, extinguish_radius_m=0.5):
        """seg_ids(H,W 정수) -> 온도(°C, float32).

        valid_mask: False 인 픽셀(하늘 등)은 주변 온도 - 10 K 로 둔다.
        points    : 픽셀 월드 좌표(H×W×3). heat_spread 가 켜져 있을 때만 쓴다.
        elapsed_s : 열이 퍼지기 시작한 뒤 지난 시간(초). heat_spread.time_constant_s 가 0 이면 안 쓴다.
        ground_truth: heat_sources 참고. 순서는 라벨 온도 -> 열 확산 -> 지면 불균일·센서 잡음.
        """
        seg_ids = np.asarray(seg_ids)
        h, w = seg_ids.shape[:2]
        hs = self.p.heat_spread
        cooled, sources_near = None, None
        if extinguished:            # 진압된 지점(map x,y,z): 열 확산의 열원에서 빼고 그 자리 픽셀을 식힌다
            def sources_near(pos):
                return any(math.hypot(pos[0] - e[0], pos[1] - e[1]) <= extinguish_radius_m
                           for e in extinguished)
            if points is not None:
                cooled = np.zeros((h, w), bool)
                for e in extinguished:
                    cooled |= np.hypot(points[..., 0] - e[0], points[..., 1] - e[1]) <= extinguish_radius_m
        timed = hs.enabled and elapsed_s is not None and hs.time_constant_s > 0
        delta = np.zeros((h, w), np.float32)
        own_heat = np.zeros((h, w), np.float32)      # 열원 라벨이 이미 준 온도차
        for idx in np.unique(seg_ids):
            label = id_to_label.get(int(idx), 'unlabelled')
            rule = self.rule_for(label)
            if rule.delta_k == 0.0:
                continue
            delta_k = rule.delta_k
            if timed and rule.cover_cm > 0:              # 묻힌 열은 덮개를 지나 서서히 올라온다
                cover = rule.cover_cm / 100
                delta_k *= (heat_rise(cover, hs.length_m, elapsed_s, hs.time_constant_s)
                            * math.exp(min(cover / hs.length_m, 700.0)))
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
                delta += layer * delta_k
            else:
                # 열원끼리는 더하지 않고 큰 값을 쓴다
                delta = np.maximum(delta, layer * delta_k)
                own_heat = np.maximum(own_heat, layer * delta_k)
        if hs.enabled and points is not None:
            sources = self.heat_sources(seg_ids, id_to_label, points, ground_truth)
            if sources_near is not None:
                sources = [src for src in sources if not sources_near(src)]
            spread = heat_spread_delta(
                points, sources,
                hs.length_m, hs.max_radius_m, absorption_map(seg_ids, id_to_label, hs.absorption),
                elapsed_s, hs.time_constant_s)
            # 열원 자신은 라벨 온도로 이미 뜨거우므로 같은 열을 두 번 더하지 않는다
            delta = delta + np.maximum(spread - own_heat, 0.0)
        if cooled is not None:
            delta = np.where(cooled, 0.0, delta)
        temps = self.p.ambient_c + delta + self._ground_texture((h, w))
        if self.p.noise_k > 0:
            temps += self._rng.normal(0.0, self.p.noise_k, (h, w)).astype(np.float32)
        if valid_mask is not None:
            temps = np.where(valid_mask, temps, self.p.ambient_c - 10.0)
        return temps.astype(np.float32)
