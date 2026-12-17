"""연기 YOLO(best.pt: RGB 입력, smoke 1클래스) 탐지 경로 테스트 (ROS·ultralytics 없이 실행).

RGB 입력 전달, 연기 기둥 밑동의 3D 위치, 열화상 근거(source) 구분, 모델 경로·클래스 확인을 검증한다.
가짜 모델은 정해진 박스를 돌려주고, 깊이·좌표 계산은 fake_scene 의 실제 장면으로 한다.
"""
import cv2
import numpy as np
import pytest

from ember_vision.detection import depth_edges
from ember_vision import yolo_utils
from ember_vision.detection import make_detector
from ember_vision.fake_scene import make_intrinsics, render_scene
from ember_vision.geometry import apply_rt, backproject, project, robust_depth
from ember_vision.tracking import SuspectRegistry


class _Tensor:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeModel:
    """Ultralytics YOLO 흉내: 준 박스를 그대로 돌려주고 받은 이미지를 기억한다."""

    def __init__(self, names, boxes=()):
        self.names, self.boxes, self.seen = names, boxes, None

    def predict(self, img, **_kw):
        self.seen = img
        rows = np.asarray(self.boxes, np.float32).reshape(-1, 6)

        class Boxes:
            xyxy, conf, cls = _Tensor(rows[:, :4]), _Tensor(rows[:, 4]), _Tensor(rows[:, 5])

            def __len__(self):
                return len(rows)
        return [type('R', (), {'boxes': Boxes()})()]


def make_yolo(monkeypatch, tmp_path, model):
    path = tmp_path / 'best.pt'
    path.write_bytes(b'x')
    monkeypatch.setattr(yolo_utils, '_load_model', lambda p: model)
    return make_detector('yolo', yolo_model=str(path), delta_threshold_k=3.0)


def scene_with_plume(x=2.5, y=0.2, r=0.17, h=0.47):
    """학습 라벨과 같은 방식(원기둥 8 모서리 투영)으로 연기 박스를 만든다."""
    K = make_intrinsics()
    sc = render_scene(K, cam_height=0.6, pitch_down_deg=10.0, objects=[])
    R, t = sc['R_map_opt'], sc['t_map_opt']
    px = [project(R.T @ (np.array([x + dx, y + dy, dz]) - t), K)
          for dx in (-r, r) for dy in (-r, r) for dz in (0.02, h)]
    us, vs = zip(*px)
    return K, sc, (min(us), min(vs), max(us), max(vs))


def locate(blob, K, sc):
    z = robust_depth(sc['depth'], blob.core_mask, 0.15, 15.0)
    return apply_rt(sc['R_map_opt'], sc['t_map_opt'], backproject(blob.u, blob.v, z, K))


def run_detect(det, sc, K, temps):
    valid = np.isfinite(sc['depth'])
    return det.detect(temps, valid, bgr=sc['rgb'][..., ::-1], depth=sc['depth'], fx=K.fx)


def test_smoke_model_receives_rgb_frame_not_thermal(monkeypatch, tmp_path):
    K, sc, box = scene_with_plume()
    model = FakeModel({0: 'smoke'}, [(*box, 0.9, 0)])
    det = make_yolo(monkeypatch, tmp_path, model)
    assert det.needs_rgb
    run_detect(det, sc, K, np.full((480, 640), 20.0, np.float32))
    assert np.array_equal(model.seen, sc['rgb'][..., ::-1])


def test_smoke_position_is_plume_base_center(monkeypatch, tmp_path):
    for x, y in ((1.6, 0.0), (2.5, 0.2), (4.0, -0.8)):
        K, sc, box = scene_with_plume(x, y)
        det = make_yolo(monkeypatch, tmp_path, FakeModel({0: 'smoke'}, [(*box, 0.9, 0)]))
        _, _, blobs = run_detect(det, sc, K, np.full((480, 640), 20.0, np.float32))
        assert len(blobs) == 1 and blobs[0].source == 'smoke'
        p = locate(blobs[0], K, sc)
        assert np.linalg.norm(p[:2] - [x, y]) < 0.1, (x, y, p)


def test_smoke_over_hot_ember_uses_ember_position_and_temperature(monkeypatch, tmp_path):
    K, sc, box = scene_with_plume(2.5, 0.2)
    u, v = project(sc['R_map_opt'].T @ (np.array([2.5, 0.2, 0.0]) - sc['t_map_opt']), K)
    temps = np.full((480, 640), 20.0, np.float32)
    temps[int(v) - 4:int(v) + 4, int(u) - 8:int(u) + 8] = 300.0
    det = make_yolo(monkeypatch, tmp_path, FakeModel({0: 'smoke'}, [(*box, 0.9, 0)]))
    _, _, blobs = run_detect(det, sc, K, temps)
    assert blobs[0].source == 'thermal' and blobs[0].peak_c == 300.0
    assert np.linalg.norm(locate(blobs[0], K, sc)[:2] - [2.5, 0.2]) < 0.1


def test_hotter_ember_behind_the_plume_is_not_taken_as_its_source(monkeypatch, tmp_path):
    """화면에서 연기 박스 안에 겹쳐 보여도 기둥 밑동보다 훨씬 뒤에 있는 열원은 다른 지점이다."""
    K, sc, box = scene_with_plume(2.0, 0.3)
    temps = np.full((480, 640), 20.0, np.float32)
    for (x, y), c in (((2.0, 0.3), 31.0), ((3.2, 0.5), 300.0)):
        u, v = project(sc['R_map_opt'].T @ (np.array([x, y, 0.0]) - sc['t_map_opt']), K)
        assert box[0] < u < box[2] and box[1] < v < box[3]
        temps[int(v) - 3:int(v) + 3, int(u) - 6:int(u) + 6] = c
    det = make_yolo(monkeypatch, tmp_path, FakeModel({0: 'smoke'}, [(*box, 0.9, 0)]))
    _, _, blobs = run_detect(det, sc, K, temps)
    assert blobs[0].source == 'thermal' and blobs[0].peak_c == 31.0
    assert np.linalg.norm(locate(blobs[0], K, sc)[:2] - [2.0, 0.3]) < 0.1


def test_smoke_and_heat_sources_are_detected_together(monkeypatch, tmp_path):
    """연기 나는 열원은 하나로 합쳐 보고하고, 연기 없는 열원도 같은 프레임에서 보고한다."""
    K, sc, box = scene_with_plume(2.5, 0.2)
    temps = np.full((480, 640), 20.0, np.float32)
    for (x, y), c in (((2.5, 0.2), 300.0), ((2.5, -1.0), 80.0)):
        u, v = project(sc['R_map_opt'].T @ (np.array([x, y, 0.0]) - sc['t_map_opt']), K)
        temps[int(v) - 4:int(v) + 4, int(u) - 8:int(u) + 8] = c
    det = make_yolo(monkeypatch, tmp_path, FakeModel({0: 'smoke'}, [(*box, 0.9, 0)]))
    _, _, blobs = run_detect(det, sc, K, temps)
    assert [(b.source, b.peak_c) for b in blobs] == [('thermal', 300.0), ('thermal', 80.0)]
    smoking, bare = blobs
    assert smoking.score == pytest.approx(0.9) and bare.score is None
    x, y, w, h = smoking.heat_bbox                     # 연기 박스(bbox) 안의 열원 박스
    assert (w, h) == (16, 8) and smoking.bbox[3] > 50
    assert bare.heat_bbox is None and bare.bbox[2:] == (16, 8)
    assert np.linalg.norm(locate(bare, K, sc)[:2] - [2.5, -1.0]) < 0.1


def test_smoke_with_base_outside_image_has_no_position(monkeypatch, tmp_path):
    K, sc, _ = scene_with_plume()
    det = make_yolo(monkeypatch, tmp_path, FakeModel({0: 'smoke'}, [(200, 100, 400, 480, 0.9, 0)]))
    _, _, blobs = run_detect(det, sc, K, np.full((480, 640), 20.0, np.float32))
    assert len(blobs) == 1 and np.isnan(robust_depth(sc['depth'], blobs[0].core_mask))


def smoke_only(monkeypatch, tmp_path, K, sc, box):
    """열 없이 연기 박스만 있는 프레임을 탐지해 그 blob 하나를 돌려준다."""
    det = make_yolo(monkeypatch, tmp_path, FakeModel({0: 'smoke'}, [(*box, 0.9, 0)]))
    _, _, blobs = run_detect(det, sc, K, np.full((480, 640), 20.0, np.float32))
    assert len(blobs) == 1 and blobs[0].source == 'smoke'
    return blobs[0]


def test_smoke_rising_from_behind_a_ridge_has_no_position(monkeypatch, tmp_path):
    """밑동이 능선 뒤에 있으면 박스 아래에 보이는 능선 앞 땅을 밑동으로 삼지 않는다."""
    K, sc, box = scene_with_plume(4.0, 0.2)
    ridge = int(box[3]) - 4                             # 이 줄 위로는 훨씬 먼 땅이 보인다
    sc['depth'][:ridge] *= 1.6
    blob = smoke_only(monkeypatch, tmp_path, K, sc, box)
    assert np.isnan(robust_depth(sc['depth'], blob.core_mask))


@pytest.mark.parametrize('x1, x2', [(0, 40), (600, 640)])
def test_smoke_cut_by_the_side_of_the_image_has_no_position(monkeypatch, tmp_path, x1, x2):
    K, sc, box = scene_with_plume()
    blob = smoke_only(monkeypatch, tmp_path, K, sc, (x1, box[1], x2, box[3]))
    assert np.isnan(robust_depth(sc['depth'], blob.core_mask))


def test_smoke_next_to_an_object_keeps_its_position(monkeypatch, tmp_path):
    K, sc, box = scene_with_plume(2.5, 0.2)
    right = int(box[2])
    sc['depth'][int(box[1]):int(box[3]) + 20, right:right + 60] = 1.8      # 바로 옆 그루터기
    blob = smoke_only(monkeypatch, tmp_path, K, sc, box)
    assert np.linalg.norm(locate(blob, K, sc)[:2] - [2.5, 0.2]) < 0.1


def test_smoke_model_without_rgb_is_an_error(monkeypatch, tmp_path):
    det = make_yolo(monkeypatch, tmp_path, FakeModel({0: 'smoke'}))
    with pytest.raises(ValueError, match='RGB'):
        det.detect(np.full((480, 640), 20.0, np.float32))


def test_thermal_model_still_receives_thermal_input(monkeypatch, tmp_path):
    model = FakeModel({0: 'hotspot', 1: 'false_positive'}, [(28, 38, 52, 62, .9, 0), (0, 0, 10, 10, .8, 1)])
    det = make_yolo(monkeypatch, tmp_path, model)
    temps = np.full((100, 100), 15.0, np.float32)
    temps[40:60, 30:50] = 30.0
    _, _, blobs = det.detect(temps)
    assert not det.needs_rgb and len(blobs) == 1 and blobs[0].source == 'thermal'
    assert np.array_equal(model.seen, yolo_utils.thermal_to_yolo_input(temps))


def test_unknown_model_classes_are_rejected(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='person'):
        make_yolo(monkeypatch, tmp_path, FakeModel({0: 'person'}))


def test_empty_model_path_uses_packaged_best_pt(monkeypatch, tmp_path):
    f = tmp_path / 'best.pt'
    monkeypatch.setattr(yolo_utils, 'default_model_paths', lambda: [str(tmp_path / 'no.pt'), str(f)])
    with pytest.raises(FileNotFoundError):
        yolo_utils.resolve_model_path('')
    f.write_bytes(b'x')
    assert yolo_utils.resolve_model_path('') == str(f)


def test_registry_keeps_thermal_evidence_over_later_smoke():
    reg = SuspectRegistry(min_hits=1)
    s = reg.update([2.0, 0.0, 0.0], 0.5, 20.5, 1.0, source='smoke', score=0.7, algorithm='yolo')
    assert s.to_dict()['source'] == 'smoke' and s.to_dict()['score'] == 0.7
    reg.update([2.2, 0.0, 0.0], 280.0, 300.0, 2.0, source='thermal', score=0.9, algorithm='yolo')
    reg.update([2.0, 0.0, 0.0], 0.5, 20.5, 3.0, source='smoke', score=0.6, algorithm='yolo')
    d = s.to_dict()
    assert d['source'] == 'thermal' and d['last_peak_c'] == 300.0 and d['score'] == 0.9
    assert d['position'][0] == pytest.approx(2.2) and d['algorithm'] == 'yolo' and d['hits'] == 3


def test_packaged_best_pt_is_a_smoke_model():
    """실제 best.pt 확인. ultralytics 나 모델 파일이 없는 PC 에서는 건너뛴다."""
    pytest.importorskip('ultralytics')
    try:
        path = yolo_utils.resolve_model_path('')
    except FileNotFoundError:
        pytest.skip('best.pt 없음')
    det = make_detector('yolo', yolo_model=path, yolo_device='cpu')
    assert det.needs_rgb and list(det.model.names.values()) == ['smoke']


def test_smoke_over_leaf_litter_keeps_its_position(monkeypatch, tmp_path):
    """낙엽 때문에 깊이가 몇 cm 씩 들쭉날쭉해도 밑동을 가려진 것으로 보지 않는다."""
    K, sc, box = scene_with_plume(1.5, 0.0)
    rng = np.random.default_rng(0)
    leaves = cv2.resize(rng.uniform(-0.08, 0.08, (120, 160)).astype(np.float32), (640, 480),
                        interpolation=cv2.INTER_NEAREST)
    sc['depth'] = np.where(sc['depth'] > 0, sc['depth'] + leaves, sc['depth']).astype(np.float32)
    assert depth_edges(sc['depth']).any()
    blob = smoke_only(monkeypatch, tmp_path, K, sc, box)
    assert np.linalg.norm(locate(blob, K, sc)[:2] - [1.5, 0.0]) < 0.2
