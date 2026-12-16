"""화면 표시용 연기 전체 영역(image_utils.smoke_plume_box) 테스트 (ROS 없이 실행).

연기 모델은 기둥 아래쪽(학습 라벨 높이 약 0.5 m)만 박스로 잡는다. 표시할 때만 박스 위로
이어지는 연기 기둥을 따라 올라가 전체를 덮는 박스를 만든다. 위치 계산용 박스는 그대로다.
"""
import numpy as np
import pytest

from ember_vision import image_utils as iu

H, W = 480, 640
GROUND = (120, 150, 185)        # BGR 황토색 땅
SKY = (125, 112, 100)           # BGR 회청색 하늘
SMOKE = (250, 235, 215)         # BGR 푸른빛 흰 연기 (Isaac Flow 연기 색)
LIGHT_SOIL = (205, 212, 220)    # BGR 햇빛 받은 밝은 흙
BOX = (280, 300, 80, 100)       # 모델이 잡은 기둥 아래쪽 (밑동 v=400)


def scene(plume_top, base=400, cx=320, lean=0.0, sky_row=None, patch=None, peak=None, ridge=None):
    """밑동 (cx, base) 에서 plume_top 까지 올라가는 연기 기둥 (None 이면 연기 없음).

    lean 은 한 줄 올라갈 때 옆으로 밀리는 픽셀 수. sky_row 위는 하늘이고,
    peak=(꼭대기 v, 밑변 폭) 이면 그 위로 솟은 산꼭대기(땅 색)가 있다.
    patch=(y1, y2, x1, x2) 는 밝고 색이 옅은 흙, ridge=(u, v, 기울기) 는 그 점을 지나는
    밝은 산등성이 선(두께 4 px)이다.
    """
    v, u = np.mgrid[:H, :W].astype(np.float32)
    img = np.empty((H, W, 3), np.float32)
    img[:] = GROUND
    if sky_row:
        img[:sky_row] = SKY
    if peak:
        top, half = peak[0], peak[1] / 2
        hill = (v < sky_row) & (v >= top) & (np.abs(u - cx) <= half * (v - top) / (sky_row - top))
        img[hill] = GROUND
    if patch:
        y1, y2, x1, x2 = patch
        img[y1:y2, x1:x2] = LIGHT_SOIL
    if ridge:
        ru, rv, slope = ridge
        img[(np.abs(v - (rv + slope * (u - ru))) <= 2) & (v < BOX[1])] = LIGHT_SOIL
    img += np.random.default_rng(0).normal(0, 4, img.shape)   # 흙 결
    if plume_top is None:
        return img.clip(0, 255).astype(np.uint8)
    hgt = np.clip((base - v) / (base - plume_top), 0, 1)
    inside = (v <= base) & (v >= plume_top)
    sigma = 6 + 14 * hgt                            # 올라갈수록 퍼지고
    a = 0.75 * (1 - 0.5 * hgt) * inside * np.exp(-(u - cx - lean * (base - v)) ** 2 / (2 * sigma ** 2))
    img = img * (1 - a[..., None]) + np.array(SMOKE, np.float32) * a[..., None]   # 옅어진다
    return img.clip(0, 255).astype(np.uint8)


def contains(outer, inner):
    x, y, w, h = outer
    a, b, c, d = inner
    return x <= a and y <= b and x + w >= a + c and y + h >= b + d


def test_box_grows_up_to_the_top_of_a_tall_plume():
    x, y, w, h = box = iu.smoke_plume_box(scene(plume_top=100), BOX)
    assert contains(box, BOX)
    assert 85 <= y <= 125                           # 기둥 꼭대기(100)까지
    assert y + h == 400                             # 밑동은 그대로
    assert x >= 280 - 40 and x + w <= 360 + 40      # 옆으로 번지지 않음


def test_leaning_plume_widens_the_box_toward_where_it_drifts():
    x, y, w, h = iu.smoke_plume_box(scene(plume_top=100, lean=0.25), BOX)
    assert y <= 125
    assert x + w >= 360 + 40                        # 꼭대기는 오른쪽으로 약 75 px 밀려 있다
    assert x >= 280 - 10                            # 반대쪽으로는 늘지 않음


def test_plume_is_followed_above_the_horizon():
    _, y, _, _ = iu.smoke_plume_box(scene(plume_top=100, sky_row=220), BOX)
    assert y <= 125


@pytest.mark.parametrize('kw', [{}, {'sky_row': 220}])
def test_box_that_already_covers_the_plume_is_kept(kw):
    assert iu.smoke_plume_box(scene(plume_top=320, **kw), BOX) == BOX


@pytest.mark.parametrize('kw', [
    {'patch': (200, 298, 270, 380)},                # 기둥보다 훨씬 넓은 밝은 흙 -> 갑자기 넓어짐
    {'patch': (200, 298, 340, 390)},                # 기둥 한쪽에 걸친 밝은 흙 -> 옆으로 튐
    {'ridge': (320, 296, 0.4)},                     # 기둥 꼭대기를 지나는 비스듬한 산등성이 선
    {'sky_row': 296, 'peak': (200, 70)},            # 바로 위 산꼭대기: 하늘보다 밝지만 색이 진함
])
def test_ground_right_above_the_plume_is_not_taken_for_smoke(kw):
    assert iu.smoke_plume_box(scene(plume_top=305, **kw), BOX) == BOX


def test_box_without_smoke_is_kept():
    assert iu.smoke_plume_box(scene(plume_top=None), BOX) == BOX


@pytest.mark.parametrize('box', [(280, 0, 80, 100), (600, 300, 80, 100), (-20, 300, 60, 100),
                                 (300, 300, 0, 0), (300, 300, 1, 1), (0, 0, W, H)])
def test_odd_boxes_do_not_crash_and_never_shrink(box):
    out = iu.smoke_plume_box(scene(plume_top=100), box)
    assert len(out) == 4 and all(isinstance(v, int) for v in out)
    assert out[1] <= box[1] and out[1] + out[3] == box[1] + box[3]


def test_input_image_is_not_changed():
    img = scene(plume_top=100)
    before = img.copy()
    iu.smoke_plume_box(img, BOX)
    assert np.array_equal(img, before)
