"""sensor_msgs/Image <-> numpy 변환 (cv_bridge 없이 동작)과 열화상 색·온도·연기 박스 표시.

cv_bridge 와 numpy 버전 충돌을 피하려고 직접 구현했다.
imgmsg_to_numpy 는 msg 속성만 읽으므로 ROS 없이도 테스트할 수 있다.
smoke_plume_box 는 /hotspot/debug_image 에 연기 박스를 기둥 전체로 그릴 때만 쓴다 (위치 계산에는 안 씀).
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


# INTERFACE_SPEC 2.2 가상 온도 -> 픽셀 강도: 배경 18~28°C, 의심 구역 55~95°C, 노출 열원 220~380°C
SPEC_TEMP_C = (-10.0, 18.0, 28.0, 55.0, 95.0, 220.0, 380.0)
SPEC_INTENSITY = (0, 20, 50, 110, 170, 220, 255)
SPEC_TICKS = tuple(zip(SPEC_INTENSITY, SPEC_TEMP_C))[1:]   # 온도 띠 눈금 (강도, °C)

# 화면 오른쪽 위 온도 띠 (px)
BAR_WIDTH, BAR_TOP, BAR_RIGHT_GAP = 16, 20, 10
BAR_HEIGHT_FRAC = 0.45
BAR_AREA_W = 80                # 띠와 눈금 글자가 차지하는 폭. 열원 온도 글자는 여기를 피한다


def draw_text(img, text, org, scale=0.45, color=(255, 255, 255)):
    """밝은 열원 위에서도 읽히도록 검은 외곽선을 두른 글자."""
    for col, thick in (((0, 0, 0), 3), (color, 1)):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def _text_size(text, scale=0.45):
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)[0]   # 외곽선 두께 포함


def draw_label(img, text, x, y, scale=0.45, color=(255, 255, 255), placed=None):
    """(x, y) 에서 시작하는 글자. 화면 밖이나 온도 띠 위로 나가면 안쪽으로 옮긴다.

    placed 에 같은 리스트를 계속 넘기면 먼저 쓴 글자와 겹치지 않는 줄로 옮긴다.
    """
    h, w = img.shape[:2]
    tw, th = _text_size(text, scale)

    def box_at(y):
        y = int(np.clip(y, th + 2, h - 4))
        beside_bar = y - th <= BAR_TOP + int(h * BAR_HEIGHT_FRAC) + 10
        x1 = max(2, min(int(x), w - (BAR_AREA_W if beside_bar else 2) - tw))
        return x1, y - th, x1 + tw, y

    def free(a):
        return all(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
                   for b in placed or ())

    boxes = [box_at(y + k * (th + 5)) for k in (0, -1, 1, -2, 2, -3, 3)]   # 가까운 줄부터
    box = next(filter(free, boxes), boxes[0])
    if placed is not None:
        placed.append(box)
    draw_text(img, text, (box[0], box[3]), scale, color)


def draw_color_bar(img, ticks, colormap=cv2.COLORMAP_INFERNO, clipped=False):
    """오른쪽 위에 온도 띠를 그리고 띠의 (x1, y1, x2, y2) 를 돌려준다.

    ticks = [(강도 0~255, °C)] 오름차순. clipped 면 맨 위 눈금에 + 를 붙인다(그 이상은 같은 색).
    """
    h, w = img.shape[:2]
    lo, hi = ticks[0][0], ticks[-1][0]
    bar_h = int(h * BAR_HEIGHT_FRAC)
    x2, y1 = w - BAR_RIGHT_GAP, BAR_TOP
    x1, y2 = x2 - BAR_WIDTH, y1 + bar_h
    levels = np.rint(np.linspace(hi, lo, bar_h)).astype(np.uint8)
    cv2.rectangle(img, (x1 - 1, y1 - 1), (x2, y2), (255, 255, 255), 1)
    img[y1:y2, x1:x2] = cv2.applyColorMap(levels[:, None], colormap)
    for level, temp in ticks:
        y = y1 + int(round((hi - level) / (hi - lo) * (bar_h - 1)))
        cv2.line(img, (x1 - 4, y), (x1 - 1, y), (255, 255, 255), 1)
        text = f'{temp:.0f}C' + ('+' if clipped and level == hi else '')
        tw, th = _text_size(text)
        draw_text(img, text, (x1 - 7 - tw, y + th // 2))
    return x1, y1, x2, y2


def overlay_heat(bgr, temps, hot_mask, smoke_boxes=(), core_mask=None):
    """RGB 사진(BGR 배열)에서 뜨거운 곳만 열화상 색으로 칠하고 온도 띠를 붙인 새 이미지.

    smoke_boxes [(x, y, w, h)] 안에서는 밝은 연기가 번진 열의 색에 가려지지 않게 더 밝은 쪽을
    남긴다. 열원 자리(core_mask)는 연기 안에서도 온도 색으로 칠한다.
    """
    img = bgr.copy()
    heat = colorize_spec_thermal(temps)
    img[hot_mask] = heat[hot_mask]
    for x, y, w, h in smoke_boxes:
        box = np.s_[y:y + h, x:x + w]
        img[box] = np.maximum(img[box], bgr[box])
    if core_mask is not None:
        img[core_mask] = heat[core_mask]
    draw_color_bar(img, SPEC_TICKS)
    return img


# 화면 표시용 연기 전체 영역 (smoke_plume_box). Lab 값(0~255) 기준
PLUME_MAX_RISE = 3.0           # 박스 높이의 몇 배 위까지 따라갈지
PLUME_MIN_BRIGHTER = 6.0       # 같은 줄 배경보다 이만큼 밝아야 연기
PLUME_MAX_CHROMA_RISE = 3.0    # 배경보다 색이 이만큼 넘게 진하면 연기가 아님 (흙·나무)


def _runs(mask):
    """1차원 bool 배열에서 True 가 이어진 구간 [(시작, 끝)] (끝 포함)."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def smoke_plume_box(bgr, bbox, max_rise=PLUME_MAX_RISE):
    """연기 모델 박스(기둥 아래쪽)를 위로 이어진 연기 기둥까지 늘린 화면 표시용 박스 (x, y, w, h).

    연기 = 같은 줄 배경(중앙값)보다 밝고 색이 더 진하지 않은 곳. 박스 윗부분의 연기 줄기에서
    한 줄씩 올라가며 앞 줄과 겹치고 폭·중심이 천천히 변하는 동안만 따라간다 (산등성이 선이나
    넓은 밝은 흙은 폭이 갑자기 변하거나 옆으로 튀어서 끊긴다). 밑변은 그대로이고 줄이지 않는다.
    위치 추정에는 쓰지 않는다 (표시 전용).
    """
    x, y, w, h = (int(v) for v in bbox)
    H, W = bgr.shape[:2]
    x1, x2 = max(0, x), min(W, x + w)                  # 화면 안에 있는 박스 폭
    top = max(0, int(y - max_rise * h))
    xa, xb = max(0, x - w), min(W, x + 2 * w)          # 배경을 함께 보도록 좌우로 넓힌 창
    if w < 2 or h < 4 or x2 - x1 < 2 or y <= top or y >= H or xb - xa < 3:
        return (x, y, w, h)
    lab = cv2.cvtColor(np.ascontiguousarray(bgr[top:min(H, y + h), xa:xb]),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    sig = max(1.0, w / 40)
    light = cv2.GaussianBlur(lab[..., 0], (0, 0), sig)
    chroma = cv2.GaussianBlur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (0, 0), sig)
    smoke = ((light - np.median(light, axis=1, keepdims=True) > PLUME_MIN_BRIGHTER)
             & (chroma - np.median(chroma, axis=1, keepdims=True) < PLUME_MAX_CHROMA_RISE))

    r0 = y - top                                       # 박스 윗변 (창 기준 행)
    band = smoke[r0:r0 + max(1, h // 4), x1 - xa:x2 - xa].mean(axis=0)
    if band.max() < 0.5:                               # 박스 윗부분에 연기 줄기가 없다
        return (x, y, w, h)
    peak = int(np.argmax(band))
    l, r = next((a + x1 - xa, b + x1 - xa) for a, b in _runs(band >= 0.5) if a <= peak <= b)
    gap, best, lo, hi = 0, r0, W, -1
    for row in range(r0 - 1, -1, -1):
        width = r - l + 1
        touch = [(a, b) for a, b in _runs(smoke[row]) if b >= l and a <= r]   # 앞 줄과 겹치는 조각
        if touch:
            a, b = touch[0][0], touch[-1][1]
            if (0.5 * width - 4 <= b - a + 1 <= 1.5 * width + 4
                    and abs((a + b) - (l + r)) / 2 <= max(2.0, 0.3 * width)):
                l, r, best, gap = a, b, row, 0
                lo, hi = min(lo, a), max(hi, b)
                continue
        gap += 1
        if gap > max(3, h // 15):
            break
    if r0 - best < max(3, h // 10):                    # 경계가 번진 몇 줄은 연기로 치지 않는다
        return (x, y, w, h)
    nx1, nx2, ny = min(x, xa + lo), max(x + w, xa + hi + 1), top + best
    return (int(nx1), int(ny), int(nx2 - nx1), int(y + h - ny))


def draw_temperatures(img, blobs):
    """탐지된 열원(detection.Blob)마다 최고 온도 지점에 십자와 온도를 표시한다."""
    for b in blobs:
        text = f'{b.peak_c:.1f}C'
        tw, th = _text_size(text, 0.5)
        y = b.peak_v - 12 if b.peak_v - 12 - th >= 2 else b.peak_v + 12 + th
        for col, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.drawMarker(img, (b.peak_u, b.peak_v), col, cv2.MARKER_CROSS, 11, thick)
        draw_label(img, text, b.peak_u - tw // 2, y, 0.5)


def spec_thermal_intensity(temps_c):
    """온도(°C) -> INTERFACE_SPEC 2.2 강도(uint8). 구간 사이는 직선으로 잇는다."""
    t = np.nan_to_num(np.asarray(temps_c, np.float32), nan=SPEC_TEMP_C[0])
    return np.rint(np.interp(t, SPEC_TEMP_C, SPEC_INTENSITY)).astype(np.uint8)


def colorize_spec_thermal(temps_c):
    """/camera/thermal_fake 용 컬러(BGR) 열화상."""
    return cv2.applyColorMap(spec_thermal_intensity(temps_c), cv2.COLORMAP_INFERNO)


def colorize_temperature(temps_c, t_min, t_max, colormap=cv2.COLORMAP_INFERNO):
    """온도(°C) 배열 -> 컬러 BGR 이미지 (t_min~t_max 선형, 오른쪽 위에 온도 띠)."""
    t = np.nan_to_num(temps_c.astype(np.float32), nan=t_min)
    span = max(float(t_max - t_min), 1e-3)
    norm = np.clip((t - t_min) / span, 0.0, 1.0)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), colormap)
    draw_color_bar(img, [(255 * i / 5, t_min + (t_max - t_min) * i / 5) for i in range(6)],
                   colormap, clipped=True)
    return img
