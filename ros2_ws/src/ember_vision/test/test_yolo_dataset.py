"""YOLO 데이터셋 만들기·전처리 테스트 (ROS, ultralytics 없이 실행)."""
import pathlib

import numpy as np

from ember_vision.fake_scene import make_intrinsics, render_scene
from ember_vision.thermal_model import ThermalParams, ThermalSimulator
from ember_vision.yolo_utils import (CLASS_NAMES, DatasetWriter, boxes_to_blobs, class_of_label,
                                        labels_from_segmentation, thermal_to_yolo_input)


def _scene(tod='day'):
    K = make_intrinsics()
    sc = render_scene(K)
    sim = ThermalSimulator(ThermalParams(time_of_day=tod, seed=1))
    valid = np.isfinite(sc['depth'])
    return sc, sim.render(sc['seg'], sc['labels'], valid), valid


def test_class_mapping():
    assert CLASS_NAMES == ['hotspot', 'false_positive']
    assert class_of_label('hotspot_3cm') == 0 and class_of_label('hotspot_exposed') == 0
    assert class_of_label('rock') == 1 and class_of_label('ash') == 1
    assert class_of_label('ground') is None and class_of_label('BACKGROUND') is None


def test_preprocess_is_uint8_3ch_and_ambient_relative():
    sc, temps, valid = _scene()
    a = thermal_to_yolo_input(temps, valid)
    b = thermal_to_yolo_input(temps + 10.0, valid)     # 주변 온도만 10 K 올림
    assert a.dtype == np.uint8 and a.shape == temps.shape + (3,)
    diff = np.abs(a[..., :2].astype(int) - b[..., :2].astype(int))
    assert diff.max() <= 1                             # dT 채널은 주변 온도와 무관 (반올림 차이만)


def test_labels_day_has_hotspots_and_warm_rock():
    sc, temps, valid = _scene('day')
    rows = labels_from_segmentation(sc['seg'], sc['labels'], temps, valid)
    classes = sorted(r[0] for r in rows)
    assert classes == [0, 0, 1]
    for c, x, y, w, h in rows:
        assert 0 < x < 1 and 0 < y < 1 and 0 < w <= 1 and 0 < h <= 1


def test_labels_night_skips_cold_rock():
    sc, temps, valid = _scene('night')
    rows = labels_from_segmentation(sc['seg'], sc['labels'], temps, valid, fp_min_dt_k=3.0)
    assert sorted(r[0] for r in rows) == [0, 0]      # 밤의 바위는 열화상에 안 보이므로 라벨 안 함


def test_labels_split_disconnected_instances_of_same_class():
    seg = np.zeros((100, 100), np.int32)
    seg[10:20, 10:20] = 2
    seg[60:80, 60:80] = 2
    temps = np.where(seg == 2, 30.0, 15.0).astype(np.float32)
    rows = labels_from_segmentation(seg, {0: 'ground', 2: 'hotspot_3cm'}, temps)
    assert len(rows) == 2


def test_dataset_writer_split_and_yaml(tmp_path):
    w = DatasetWriter(str(tmp_path), block_size=2, val_every=5)
    img = np.zeros((8, 8, 3), np.uint8)
    for i in range(20):
        w.add(img, [(0, 0.5, 0.5, 0.2, 0.2)])
    n_train = len(list((tmp_path / 'images' / 'train').glob('*.png')))
    n_val = len(list((tmp_path / 'images' / 'val').glob('*.png')))
    assert (n_train, n_val) == (16, 4)
    lbl = next((tmp_path / 'labels' / 'train').glob('*.txt')).read_text()
    assert lbl.strip() == '0 0.500000 0.500000 0.200000 0.200000'
    y = (tmp_path / 'data.yaml').read_text()
    assert 'hotspot' in y and 'false_positive' in y and 'train: images/train' in y


def test_dataset_writer_resumes_numbering(tmp_path):
    img = np.zeros((8, 8, 3), np.uint8)
    DatasetWriter(str(tmp_path)).add(img, [])
    w2 = DatasetWriter(str(tmp_path))
    w2.add(img, [])
    names = sorted(p.name for p in pathlib.Path(tmp_path).rglob('*.png'))
    assert len(set(names)) == 2


def test_boxes_to_blobs_gives_depth_mask_and_peak():
    temps = np.full((100, 100), 15.0, np.float32)
    temps[40:60, 30:50] = 30.0
    dt = temps - 15.0
    blobs = boxes_to_blobs(temps, dt, [(28, 38, 52, 62, 0.9, 0), (0, 0, 10, 10, 0.8, 1)])
    assert len(blobs) == 1                       # false_positive 클래스는 의심 지점으로 내지 않음
    b = blobs[0]
    assert abs(b.u - 39.5) < 1 and abs(b.v - 49.5) < 1
    assert b.core_mask.sum() == 400 and abs(b.peak_dt_k - 15.0) < 1e-6


def test_random_thermal_params_in_range():
    from ember_vision.yolo_utils import random_thermal_params
    rng = np.random.default_rng(0)
    ps = [random_thermal_params(rng) for _ in range(200)]
    assert all(5.0 <= p.ambient_c <= 30.0 for p in ps)
    assert {p.time_of_day for p in ps} == {'day', 'night'}
    assert all(1.0 <= p.default_cover_cm <= 5.0 for p in ps)


def test_yolo_registered_and_needs_model():
    import pytest
    from ember_vision.detection import available_detectors, make_detector
    from ember_vision.yolo_utils import YoloDetector
    assert 'yolo' in available_detectors() and YoloDetector.name == 'yolo'
    with pytest.raises(ValueError):
        make_detector('yolo', delta_threshold_k=3.0, yolo_model='')


def test_yolo_detector_detect_with_fake_model():
    from ember_vision.yolo_utils import YoloDetector

    class T:
        def __init__(self, a):
            self.a = np.asarray(a, np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    class Boxes:
        xyxy = T([[28, 38, 52, 62], [0, 0, 10, 10]])
        conf = T([0.9, 0.8])
        cls = T([0, 1])

        def __len__(self):
            return 2

    class FakeModel:
        def predict(self, img, **kw):
            assert img.dtype == np.uint8 and img.shape == (100, 100, 3)
            return [type('R', (), {'boxes': Boxes()})()]

    det = YoloDetector.__new__(YoloDetector)
    det.model, det.conf, det.imgsz, det.device = FakeModel(), 0.3, 640, None
    temps = np.full((100, 100), 15.0, np.float32)
    temps[40:60, 30:50] = 30.0
    ambient, dt, blobs = det.detect(temps)
    assert abs(ambient - 15.0) < 1e-6 and len(blobs) == 1 and abs(blobs[0].score - 0.9) < 1e-6
