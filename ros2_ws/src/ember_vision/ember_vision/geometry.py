"""카메라 기하: 픽셀+깊이 -> 3D, 3D -> 픽셀, TF 계산 (ROS 없이 테스트 가능).

카메라 좌표계는 ROS optical 규약: x 오른쪽, y 아래, z 앞.
"""
import math

import numpy as np


class Intrinsics:
    def __init__(self, fx, fy, cx, cy, width, height):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.width, self.height = int(width), int(height)

    @classmethod
    def from_camera_info(cls, msg):
        k = msg.k
        return cls(k[0], k[4], k[2], k[5], msg.width, msg.height)

    def scaled_to(self, width, height):
        """열화상 해상도가 camera_info 와 다를 때 맞춰준다."""
        sx, sy = width / self.width, height / self.height
        return Intrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, width, height)


def backproject(u, v, z, K: Intrinsics):
    """픽셀 (u, v) 와 깊이 z(m, 광축 방향) -> 카메라 좌표 (x, y, z)."""
    return np.array([(u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z], dtype=np.float64)


def project(p, K: Intrinsics):
    """카메라 좌표 -> 픽셀. 카메라 뒤면 None."""
    x, y, z = p
    if z <= 1e-6:
        return None
    return (K.fx * x / z + K.cx, K.fy * y / z + K.cy)


def robust_depth(depth, mask, min_m=0.05, max_m=50.0):
    """mask 영역의 유효 깊이 중앙값. 없으면 nan."""
    vals = depth[mask]
    vals = vals[np.isfinite(vals) & (vals > min_m) & (vals < max_m)]
    if vals.size == 0:
        return float('nan')
    return float(np.median(vals))


# ---------------------------------------------------------------------------
def quat_to_rot(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """회전 행렬 -> (x, y, z, w)."""
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (x, y, z, w)


def transform_to_rt(tf_stamped):
    """geometry_msgs/TransformStamped -> (R 3x3, t 3)."""
    tr = tf_stamped.transform.translation
    q = tf_stamped.transform.rotation
    return quat_to_rot(q.x, q.y, q.z, q.w), np.array([tr.x, tr.y, tr.z])


def apply_rt(R, t, p):
    return R @ np.asarray(p, dtype=np.float64) + t


# Isaac/USD 카메라 프림(-Z 앞, +Y 위) 또는 ROS 바디 규약(+X 앞, +Z 위) 프레임을
# optical 로 바꿀 때 쓰는 회전. 정적 TF 를 따로 못 붙일 때를 대비한 옵션.
OPTICAL_FROM_BODY = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)  # body(x앞)->optical
OPTICAL_FROM_USD = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)   # usd(-z앞)->optical


def depth_to_points(depth, K: Intrinsics, R, t):
    """깊이 영상(H×W, m) -> 픽셀마다의 좌표 (H×W×3). optical 좌표에 (R, t) 를 적용한다.

    깊이가 없는 픽셀(하늘 등)은 nan.
    """
    h, w = depth.shape
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    p = backproject(u, v, z, K).reshape(3, -1)
    return apply_rt(R, np.reshape(t, (3, 1)), p).T.reshape(h, w, 3)


def optical_to_frame_rotation(convention):
    """optical 좌표 -> 이미지 header.frame_id 좌표로 바꾸는 회전.

    optical : frame_id 가 이미 optical 프레임 (기본)
    ros_body: frame_id 가 +X 앞, +Z 위 규약
    usd     : frame_id 가 USD 카메라 규약(-Z 앞, +Y 위)
    """
    if convention == 'ros_body':
        return OPTICAL_FROM_BODY.T
    if convention == 'usd':
        return OPTICAL_FROM_USD.T
    return np.eye(3)


def look_down_camera_rotation(pitch_down_rad, yaw_rad=0.0):
    """map 에서 yaw 방향을 보고 pitch 만큼 아래를 보는 optical 카메라의 R_map_optical.

    열(column) = optical x(오른쪽), y(아래), z(앞) 을 map 에서 표현한 것.
    """
    cp, sp = math.cos(pitch_down_rad), math.sin(pitch_down_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    fwd = np.array([cp * cy, cp * sy, -sp])
    right = np.array([sy, -cy, 0.0])
    down = np.cross(fwd, right)
    return np.column_stack([right, down, fwd])
