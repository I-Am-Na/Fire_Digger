"""열화상 영상 표시(온도 띠, 열원별 온도 글자) 테스트 (ROS 없이 실행).

/camera/thermal_fake 와 /hotspot/debug_image 에 그리는 image_utils 함수가 대상이다.
띠의 색이 실제 화면 색과 같은 온도를 뜻하는지, 글자가 화면·띠와 겹치지 않는지 확인한다.
"""
import cv2
import numpy as np
import pytest

from ember_vision import image_utils as iu
from ember_vision.detection import ThresholdDetector


@pytest.fixture
def texts(monkeypatch):
    """화면에 쓴 글자와 차지한 사각형 (text, x1, y1, x2, y2). 외곽선 중복은 하나로 친다."""
    seen = []
    real = cv2.putText

    def spy(img, text, org, font, scale, color, thick=1, *a):
        (w, h), _ = cv2.getTextSize(text, font, scale, thick)
        item = (text, org[0], org[1] - h, org[0] + w, org[1])
        if text not in [s[0] for s in seen]:
            seen.append(item)
        return real(img, text, org, font, scale, color, thick, *a)
    monkeypatch.setattr(iu.cv2, 'putText', spy)
    return seen


def hot_scene(*spots):
    temps = np.full((480, 640), 20.0, np.float32)
    for u, v, c in spots:
        temps[max(0, v - 8):v + 8, max(0, u - 12):u + 12] = c
    return temps, ThresholdDetector().detect(temps)[2]


def test_color_bar_is_top_right_and_uses_image_colors(texts):
    temps, _ = hot_scene()
    img = iu.colorize_spec_thermal(temps)
    before = img.copy()
    x1, y1, x2, y2 = iu.draw_color_bar(img, iu.SPEC_TICKS)
    assert x1 > 320 and y2 < 300                                # 오른쪽 위
    changed = np.argwhere((img != before).any(axis=2))
    assert changed[:, 1].min() >= 480 and changed[:, 0].max() < 300

    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_INFERNO)[:, 0]
    mid = (x1 + x2) // 2
    assert np.array_equal(img[y1, mid], lut[255])               # 위 = 가장 뜨거움
    assert np.array_equal(img[y2 - 1, mid], lut[iu.SPEC_TICKS[0][0]])


def test_spec_bar_shows_spec_temperatures_at_matching_heights(texts):
    img = iu.colorize_spec_thermal(hot_scene()[0])
    iu.draw_color_bar(img, iu.SPEC_TICKS)
    assert [t[0] for t in texts] == ['18C', '28C', '55C', '95C', '220C', '380C']
    tops = [t[2] for t in texts]
    assert tops == sorted(tops, reverse=True)                   # 뜨거울수록 위
    for a, b in zip(texts, texts[1:]):
        assert b[4] < a[2]                                      # 글자끼리 겹치지 않음
    assert all(0 <= t[1] and t[3] <= 640 and t[2] >= 0 for t in texts)


def test_linear_image_has_bar_with_its_own_range(texts):
    iu.colorize_temperature(hot_scene()[0], 5.0, 60.0)
    labels = [t[0] for t in texts]
    assert labels[0] == '5C' and labels[-1] == '60C+'           # 60°C 초과는 같은 색


def test_each_hotspot_shows_its_peak_temperature(texts):
    temps, blobs = hot_scene((200, 200, 300.4), (400, 350, 72.0))
    img = iu.colorize_spec_thermal(temps)
    iu.draw_temperatures(img, blobs)
    assert sorted(t[0] for t in texts) == ['300.4C', '72.0C']
    for t in texts:
        u, v = (200, 200) if t[0] == '300.4C' else (400, 350)
        assert abs((t[1] + t[3]) / 2 - u) < 60 and abs(t[4] - v) < 40


def test_no_hotspot_leaves_image_unchanged():
    temps, blobs = hot_scene()
    img = iu.colorize_spec_thermal(temps)
    before = img.copy()
    iu.draw_temperatures(img, blobs)
    assert np.array_equal(img, before)


@pytest.mark.parametrize('x,y', [(600, 100), (600, 400), (-5, 3)])
def test_long_label_is_moved_inside_and_off_the_bar(texts, x, y):
    img = np.zeros((480, 640, 3), np.uint8)
    iu.draw_label(img, '#12 thermal 285.6C (+265.5K) 2.1m', x, y)
    _, x1, y1, x2, y2 = texts[0]
    assert x1 >= 0 and y1 >= 0 and x2 <= 640 and y2 <= 480
    assert x2 <= 640 - iu.BAR_AREA_W or y1 > 300


@pytest.mark.parametrize('u,v', [(2, 2), (637, 477), (2, 477), (560, 100), (625, 60)])
def test_label_stays_inside_image_and_off_the_bar(texts, u, v):
    temps, blobs = hot_scene((u, v, 300.0))
    img = iu.colorize_spec_thermal(temps)
    iu.draw_temperatures(img, blobs)
    _, x1, y1, x2, y2 = texts[0]
    assert x1 >= 0 and y1 >= 0 and x2 <= 640 and y2 <= 480
    texts.clear()
    bar = iu.draw_color_bar(img, iu.SPEC_TICKS)
    left = min([bar[0]] + [t[1] for t in texts])
    assert x2 <= left or y1 > bar[3]


def test_heat_is_painted_on_rgb_only_where_hot(texts):
    """연기 YOLO 화면: RGB 위에서 뜨거운 곳만 온도 띠와 같은 색이 되고 나머지 사진은 그대로다."""
    temps, _ = hot_scene((200, 200, 300.0))
    rgb = np.full((480, 640, 3), 90, np.uint8)
    out = iu.overlay_heat(rgb, temps, temps > 23.0)
    assert np.array_equal(out[200, 200], iu.colorize_spec_thermal(temps)[200, 200])
    assert (out[300:, :] == 90).all() and (out[:, :150] == 90).all()
    assert [t[0] for t in texts] == ['18C', '28C', '55C', '95C', '220C', '380C']
    assert (rgb == 90).all()                                    # 원본은 바꾸지 않음


def test_smoke_stays_visible_over_spread_heat_but_the_ember_is_painted():
    temps = np.full((480, 640), 80.0, np.float32)                # 번진 열
    temps[300:310, 200:220] = 300.0                              # 열원
    rgb = np.full((480, 640, 3), 30, np.uint8)
    rgb[200:320, 190:230] = 235                                  # 연기
    core = temps > 200
    out = iu.overlay_heat(rgb, temps, temps > 23.0, [(180, 190, 60, 130)], core)
    heat = iu.colorize_spec_thermal(temps)
    assert (out[250, 210] >= 235).all()                          # 연기가 열 색에 덮이지 않음
    assert np.array_equal(out[305, 210], heat[305, 210])         # 열원은 온도 색 그대로
    assert np.array_equal(out[250, 100], heat[250, 100])         # 박스 밖 번진 열도 그대로


@pytest.mark.parametrize('y', [140, 12])
def test_labels_given_the_same_place_do_not_overlap(texts, y):
    img, placed = np.zeros((480, 640, 3), np.uint8), []
    for i in range(3):
        iu.draw_label(img, f'#{i} 0.88 285.5C 2.1m', 200 + 60 * i, y, placed=placed)
    boxes = [t[1:] for t in texts]
    for i, a in enumerate(boxes):
        assert a[1] >= 0
        for b in boxes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
