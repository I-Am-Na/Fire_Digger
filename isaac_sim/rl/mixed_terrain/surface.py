"""혼합 훈련장의 5cm 지면과 돌·통나무의 노출 형상을 생성한다.
plan.json의 구역별 상한을 실제 삼각형 기울기로 제한하고 타일 가장자리를 연결한다.
물리·센서용 표면과 장애물을 제외한 기준 지면을 구분한다.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter, grey_erosion

STEP = 0.05
N = 200
AXIS = np.linspace(-5, 5, N + 1)
X, Y = np.meshgrid(AXIS, AXIS)
EDGE = np.minimum(5 - abs(X), 5 - abs(Y))
SAFE = EDGE >= 1
CANDIDATES = [(0, 0), (.2, 0), (-.2, 0), (0, .2), (0, -.2)]


def slopes(h, step=STEP):
    """격자 왼쪽 아래에서 오른쪽 위로 연결한 두 삼각형 중 큰 경사를 반환한다."""
    dx = np.diff(h, axis=1) / step
    dy = np.diff(h, axis=0) / step
    rise = np.maximum(np.hypot(dx[:-1], dy[:, 1:]), np.hypot(dx[1:], dy[:, :-1]))
    return np.degrees(np.arctan(rise))


def ground(cell, seed):
    kind = cell["base"]
    cap = cell["slope_cap_deg"]
    if not cap:
        return np.zeros_like(X)
    rng = np.random.default_rng([seed, cell["level"], cell["column"], 2])
    theta = rng.uniform(0, 2 * np.pi)
    u, v = X*np.cos(theta) + Y*np.sin(theta), Y*np.cos(theta) - X*np.sin(theta)
    if kind == "H":
        h = 1.5*np.cos(u * .92 + rng.uniform(-1, 1)) + .45*np.cos(1.2*v)
    elif kind == "M":
        # 서로 다른 길이의 능선과 골짜기. 모서리에서 급격한 단차가 생기지 않도록 제한한다.
        phase = rng.uniform(-np.pi, np.pi, 5)
        h = 1.4*np.sin(.82*u + .56*np.sin(v + phase[0]) + phase[1])
        h += .72*np.sin(v*1.35 + phase[2]) + .16*np.sin(2.9*u + 1.7*v + phase[3])
        h += .08*np.sin(3.8*v - u + phase[4])
    else:
        h = u
    limit = np.maximum(EDGE-.45, 0.)
    h = gaussian_filter(np.clip(h, -limit, limit), 2, mode="constant")
    if kind == "M":
        # 국소 요철은 스폰 시 발 높이를 함께 검사한다.
        for scale, amplitude in ((.26, .055), (.12, .014)):
            noise = gaussian_filter(rng.normal(size=X.shape), scale / STEP)
            h += np.minimum(EDGE, 1.) * amplitude * noise / noise.std()
        # 과도한 국소 경사만 낮춰 한두 개 돌출점 때문에 나머지 지형이 평탄해지지 않도록 한다.
        yy, xx = np.mgrid[-1:2, -1:2]
        cone = -np.hypot(xx, yy) * STEP * 1.18
        for _ in range(42):
            h = grey_erosion(h, structure=cone)
        h = gaussian_filter(h, 1.4)
        h = np.clip(h, -EDGE, EDGE)
        h[EDGE == 0] = 0
    angle = cap if kind == "S" else cap * rng.uniform(.9, 1.)
    return h * (math.tan(math.radians(angle)) / math.tan(math.radians(slopes(h).max())))


def objects(cell, seed):
    """ 돌은 타원형 둔덕, 통나무는 끝을 둥글린 원통 상부로 근사한다. """
    layer = np.zeros_like(X)
    if cell["kind"] not in ("R", "L", "C"):
        return layer, []
    rng = np.random.default_rng([seed, cell["level"], cell["column"], 3])
    is_log = cell["kind"] == "L" or (cell["kind"] == "C" and cell["level"] % 2 == 0)
    count = 3 if is_log else 7
    angle = rng.uniform(-np.pi, np.pi)
    rows = []
    for j in range(count):
        a = angle + 2*np.pi*j/count + rng.uniform(-.13, .13)
        dist = rng.uniform(1.95, 2.9) if is_log else rng.uniform(1.85, 3.45)
        x, y = np.round(np.array([np.cos(a), np.sin(a)]) * dist / STEP) * STEP
        theta = a + np.pi/2 + rng.uniform(-.46, .46)
        u = (X-x)*np.cos(theta) + (Y-y)*np.sin(theta)
        v = (Y-y)*np.cos(theta) - (X-x)*np.sin(theta)
        if is_log:
            length = rng.uniform(1.1, 1.9)
            width = max(.20, 2*cell["log_max_cm"]*.01)
            d2 = (np.maximum(abs(u)-length/2, 0)**2 + v*v) / (width/2)**2
            length += width
            cap = cell["log_max_cm"]
        else:
            length, width = rng.uniform(.42, .78), rng.uniform(.35, .66)
            d2 = (2*u/length)**2 + (2*v/width)**2
            cap = cell["rock_max_cm"]
        height = .01 * (cap if not j else rng.uniform(max(5 if is_log else 3, cap*.72), cap))
        bump = height * np.maximum(1-d2, 0)**(.5 if is_log else 1.25)
        if np.any((layer > 0) & (bump > 0)):
            raise ValueError(f"장애물 중복 {cell['tile']}")
        layer += bump
        rows.append(dict(tile=cell["tile"], kind="log" if is_log else "rock",
                         x=cell["x_m"]+x, y=cell["y_m"]+y, yaw_deg=np.degrees(theta)%180,
                         length_m=length, width_m=width, exposed_m=height))
    # 5cm 격자 대각선만큼 여유를 둬 삼각형 전체의 이격을 보장한다.
    if np.any(layer[(np.hypot(X,Y) < 1.25 + np.sqrt(2)*STEP) | (EDGE < .6)] > 0):
        raise ValueError(f"장애물 여백 부족 {cell['tile']}")
    return layer, rows


def tile_slice(cell):
    i, j = (cell["column"]-1)*N, (cell["level"]-1)*N
    return np.s_[i:i+N+1, j:j+N+1]


def make_surface(cells, seed):
    heights = np.zeros((10*N+1, 10*N+1), dtype=np.float32)
    obstacles = np.zeros_like(heights)
    entities, stats = [], []
    for c in cells:
        region = tile_slice(c)
        # W는 같은 상한의 S 또는 F와 동일한 표면을 써서 재질 효과만 비교한다.
        ref = c
        if c["kind"] == "W":
            ref = next(k for k in cells if k["kind"] == c["base"] and
                       k["slope_cap_deg"] == c["slope_cap_deg"])
        h = ground(ref, seed).astype(np.float32)
        layer, rows = objects(c, seed)
        if not np.isfinite(h).all() or np.any(h[EDGE == 0]):
            raise ValueError(c["tile"])
        heights[region] = h
        obstacles[region] = layer
        entities.extend(rows)
        angles = slopes(h)
        if angles.max() > c["slope_cap_deg"]+.001:
            raise ValueError(f"경사 한계 초과 {c['tile']}")
        iy, ix = np.gradient(h[::2,::2], .1)
        inside = np.degrees(np.arctan(np.hypot(ix, iy)))[10:-10,10:-10]
        stats.append(dict(**c, reference_tile=ref["tile"], objects=len(rows),
                          ground_max_deg=round(float(angles.max()), 4),
                          ground_mean_10cm_deg=round(float(inside.mean()), 3),
                          height_span_m=round(float(np.ptp(h)), 4)))
    return heights, obstacles, stats, entities
