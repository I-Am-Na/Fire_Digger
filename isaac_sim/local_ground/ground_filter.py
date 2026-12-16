"""회피용 Depth 한 프레임에서 주변 지면을 추정하고 돌출된 점을 남긴다.
depth_avoid_nav_node의 자기 몸체 제거·odom 변환 직후, XY 축소 전에 사용한다.
카메라별 월드 좌표와 몸통 위치만 사용하며 맵 파일이나 ROS에 의존하지 않는다.
"""
import numpy as np


# 8 cm 격자의 두 칸 이내를 참조한다. 먼 표본은 경사에 따른 높이 차이를 허용한다.
_CELL = 0.08
_RADIUS = 5
_SLOPE = np.tan(np.deg2rad(20.0))
_OFFSETS = tuple(
    (dy, dx, _SLOPE * max(0.0, _CELL * np.hypot(dx, dy) - 0.10))
    for dy in range(-_RADIUS, _RADIUS + 1)
    for dx in range(-_RADIUS, _RADIUS + 1)
    if 0 < max(abs(dx), abs(dy)) <= 2
)


# 원거리 경사면은 4픽셀 간격으로 투영하면 표본 사이가 두 칸보다 넓을 수 있다.
_FAR_Y, _FAR_X = np.mgrid[-_RADIUS:_RADIUS+1, -_RADIUS:_RADIUS+1].reshape(2, -1)
_FAR = np.maximum(np.abs(_FAR_Y), np.abs(_FAR_X)) > 2
_FAR_X, _FAR_Y = _FAR_X[_FAR], _FAR_Y[_FAR]
_FAR_RISE = _SLOPE * (_CELL * np.hypot(_FAR_X, _FAR_Y) - 0.10)


def filter_local_ground(points_world, base_xyz, base_height, min_height, max_height):
    """odom 좌표의 유한한 점 중 추정 지면 위 [min_height, max_height] m를 반환한다."""
    points = points_world[np.isfinite(points_world).all(axis=1)]
    if not len(points):
        return points

    # 몸통 기준으로 격자를 잡아 월드 원점 및 절대 고도에 의존하지 않는다.
    xy = points[:, :2] - base_xyz[:2]
    z = points[:, 2]
    ij = np.floor(xy / _CELL).astype(np.int64)
    ij -= ij.min(axis=0)
    width, height = ij.max(axis=0) + 1 + 2 * _RADIUS
    keys = (ij[:, 1] + _RADIUS) * width + ij[:, 0] + _RADIUS
    lows = np.full(width * height, np.inf)
    np.minimum.at(lows, keys, z)

    # 각 셀의 최저점과 이웃 셀에서 허용 경사로 올라올 수 있는 높이 중 작은 값을 쓴다.
    # 빈 셀은 +inf로 두어 가상의 지면을 만들지 않는다.
    occupied, index = np.unique(keys, return_inverse=True)
    nearby = np.full(len(occupied), np.inf)
    for dy, dx, allowance in _OFFSETS:
        np.minimum(nearby, lows[occupied + dy * width + dx] + allowance, out=nearby)
    sparse = ~np.isfinite(nearby)
    if np.any(sparse):
        offsets = _FAR_Y * width + _FAR_X
        outer = lows[occupied[sparse, None] + offsets]
        nearby[sparse] = np.min(outer + _FAR_RISE, axis=1)
    neighbor = nearby[index]
    foot_z = base_xyz[2] - base_height
    upper = foot_z + _SLOPE * np.hypot(xy[:, 0], xy[:, 1])
    local = np.minimum(lows[keys], neighbor)
    # 단독 표본을 자기 자신의 지면으로 확정하지 않는다. 주변이 비면 발밑을 보조 기준으로 쓴다.
    isolated = ~np.isfinite(neighbor) & (z == lows[keys])
    ground = np.where(isolated, foot_z, np.minimum(local, upper))
    h = z - ground
    return points[(h >= min_height) & (h <= max_height)]
