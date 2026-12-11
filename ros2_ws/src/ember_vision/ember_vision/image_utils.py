"""sensor_msgs/Image <-> numpy 변환 (cv_bridge 없이 동작).

cv_bridge 와 numpy 버전 충돌을 피하려고 직접 구현했다.
imgmsg_to_numpy 는 msg 속성만 읽으므로 ROS 없이도 테스트할 수 있다.
"""
import array
import functools
import json
import math
import traceback

import cv2
import numpy as np

# encoding -> (numpy dtype, 채널 수)
_ENCODINGS = {
    '32FC1': (np.float32, 1),
    '64FC1': (np.float64, 1),
    '32SC1': (np.int32, 1),
    '32UC1': (np.uint32, 1),   # 표준은 아니지만 일부 퍼블리셔가 사용
    '16UC1': (np.uint16, 1),
    '16SC1': (np.int16, 1),
    '8UC1': (np.uint8, 1),
    'mono8': (np.uint8, 1),
    'mono16': (np.uint16, 1),
    'rgb8': (np.uint8, 3),
    'bgr8': (np.uint8, 3),
    'rgba8': (np.uint8, 4),
    'bgra8': (np.uint8, 4),
}


def imgmsg_to_numpy(msg):
    """sensor_msgs/Image -> numpy 배열 (H, W) 또는 (H, W, C)."""
    if msg.encoding not in _ENCODINGS:
        raise ValueError(f'지원하지 않는 encoding: {msg.encoding}')
    dtype, ch = _ENCODINGS[msg.encoding]
    dt = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
    row_bytes = msg.width * dt.itemsize * ch
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    raw = raw.reshape(msg.height, msg.step)[:, :row_bytes]
    arr = np.ascontiguousarray(raw).view(dt)
    if ch == 1:
        arr = arr.reshape(msg.height, msg.width)
    else:
        arr = arr.reshape(msg.height, msg.width, ch)
    return arr.astype(dt.newbyteorder('='), copy=False)


def numpy_to_imgmsg(arr, encoding, header=None):
    """numpy 배열 -> sensor_msgs/Image."""
    from sensor_msgs.msg import Image  # ROS 의존은 여기서만

    if encoding not in _ENCODINGS:
        raise ValueError(f'지원하지 않는 encoding: {encoding}')
    dtype, ch = _ENCODINGS[encoding]
    arr = np.ascontiguousarray(arr, dtype=dtype)
    msg = Image()
    if header is not None:
        msg.header = header
    msg.height = int(arr.shape[0])
    msg.width = int(arr.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(msg.width * arr.dtype.itemsize * ch)
    msg.data = pack_bytes(arr)
    return msg


def pack_bytes(arr):
    """Image.data 용 array('B').

    bytes 를 그대로 넣으면 rosidl 이 바이트마다 타입 검사를 해서 640x480 한 장에
    수십 ms 가 걸린다. array('B') 는 검사를 건너뛴다 (cv_bridge 와 같은 방식).
    """
    out = array.array('B')
    out.frombytes(np.ascontiguousarray(arr).tobytes())
    return out


def _sanitize(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.generic):
        return _sanitize(o.item())
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    if isinstance(o, np.ndarray):
        return _sanitize(o.tolist())
    return o


def dumps_safe(obj):
    """NaN/inf 는 null 로, numpy 값은 파이썬 값으로 바꿔 JSON 문자열을 만든다."""
    return json.dumps(_sanitize(obj), ensure_ascii=False, allow_nan=False)


def guarded(fn):
    """ROS 콜백용: 예외가 나도 노드가 죽지 않게 로그만 남기고 None 을 돌려준다."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(
                f'{fn.__name__} 처리 중 오류: {e!r}\n{traceback.format_exc(limit=3)}',
                throttle_duration_sec=2.0)
            return None
    return wrapper


def write_image(path, img):
    """cv2.imwrite 는 실패해도 False 만 돌려주므로 예외로 바꾼다."""
    if not cv2.imwrite(path, img):
        raise OSError(f'이미지 저장 실패: {path}')


def to_bgr8(arr, encoding):
    """스냅샷 저장용: 어떤 컬러/모노 이미지든 BGR uint8 로 변환."""
    if encoding == 'bgr8':
        return arr
    if encoding == 'rgb8':
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if encoding == 'rgba8':
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if encoding == 'bgra8':
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if encoding in ('mono8', '8UC1'):
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    # 그 밖의 1채널(깊이 등)은 0~255 로 정규화해서 보여준다
    a = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)


def colorize_temperature(temps_c, t_min, t_max, colormap=cv2.COLORMAP_INFERNO):
    """온도(°C) 배열 -> 컬러 BGR 이미지."""
    t = np.nan_to_num(temps_c.astype(np.float32), nan=t_min)
    span = max(float(t_max - t_min), 1e-3)
    norm = np.clip((t - t_min) / span, 0.0, 1.0)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), colormap)
    cv2.putText(img, f'{t_min:.0f}C - {t_max:.0f}C', (8, img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img
