"""코드 리뷰 지적 3건의 회귀 테스트 (ROS 없이 실행).

1. 새 미션에서 이전 미션·IDLE 때 쌓인 의심 지점이 다시 보고되지 않는다 (tracking, 어댑터).
2. 연기 밑동 깊이가 NaN 이어도 탐지 결과에 NaN 좌표나 (0, 0) 픽셀 온도가 들어가지 않는다.
3. /vision/capture_verify 목표가 화면 밖이면 가장자리 픽셀로 재지 않고 실패로 돌려준다.
"""
import math

import numpy as np

from ember_vision.fake_scene import make_intrinsics, render_scene
from ember_vision.geometry import project
from ember_vision.tracking import SuspectRegistry, mission_update
from ember_vision.vision_spec_adapter_node import (VERIFY_ERROR_CODES, SpecAdapterCore,
                                                   measure_target)
from ember_vision.yolo_utils import smoke_boxes_to_blobs


# 1 ---------------------------------------------------------------------------
def test_registry_reset_drops_suspects_but_keeps_ids_unique():
    reg = SuspectRegistry(min_hits=1)
    old = reg.update([1.0, 0.0, 0.0], 50.0, 70.0, 0.0)
    reg.reset()
    assert reg.all() == []
    assert reg.update([1.0, 0.0, 0.0], 50.0, 70.0, 1.0).id > old.id


def test_mission_update_resets_only_on_a_new_mission_id():
    assert mission_update(None, {'mission_id': None, 'state': 'IDLE'}) == (None, False)
    assert mission_update(None, {'mission_id': 'm1', 'state': 'PATROL'}) == ('m1', True)
    assert mission_update('m1', {'mission_id': 'm1', 'state': 'APPROACH'}) == ('m1', False)
    assert mission_update('m1', {'mission_id': 'm1', 'state': 'IDLE'}) == ('m1', False)
    assert mission_update('m1', {'mission_id': 'm2', 'state': 'PATROL'}) == ('m2', True)
    assert mission_update('m2', {'mission_id': None, 'state': 'IDLE'}) == (None, False)


def test_adapter_ignores_suspects_listed_for_another_mission():
    """탐지 노드가 아직 새 미션을 받기 전에 보낸 목록(이전 미션 것)은 보고하지 않는다."""
    core = SpecAdapterCore(require_patrol=True)
    core.on_mission_state({'mission_id': 'm2', 'state': 'PATROL'})
    item = {'id': 4, 'state': 'suspect', 'position': [2.0, 0.0, 0.0], 'hits': 4,
            'max_dt_k': 150.0, 'last_peak_c': 170.0}
    assert core.collect_new_suspects({'mission_id': 'm1', 'suspects': [item]}) == []
    assert core.collect_new_suspects({'mission_id': None, 'suspects': [item]}) == []
    assert len(core.collect_new_suspects({'mission_id': 'm2', 'suspects': [item]})) == 1


def test_adapter_still_accepts_suspects_without_mission_id():
    core = SpecAdapterCore(require_patrol=True)
    core.on_mission_state({'mission_id': 'm1', 'state': 'PATROL'})
    item = {'id': 1, 'state': 'suspect', 'position': [2.0, 0.0, 0.0], 'hits': 4,
            'max_dt_k': 150.0, 'last_peak_c': 170.0}
    assert len(core.collect_new_suspects({'suspects': [item]})) == 1


# 2 ---------------------------------------------------------------------------
def _plume_scene():
    K = make_intrinsics()
    sc = render_scene(K, cam_height=0.6, pitch_down_deg=10.0, objects=[])
    R, t = sc['R_map_opt'], sc['t_map_opt']
    px = [project(R.T @ (np.array([2.5 + dx, 0.2 + dy, dz]) - t), K)
          for dx in (-0.17, 0.17) for dy in (-0.17, 0.17) for dz in (0.02, 0.47)]
    us, vs = zip(*px)
    return K, sc, (min(us), min(vs), max(us), max(vs))


def _smoke_blob(depth, box, K):
    temps = np.full(depth.shape, 20.0, np.float32)
    temps[0, 0] = 999.0                      # (0, 0) 을 재면 바로 드러나게
    dt = temps - 20.0
    blobs = smoke_boxes_to_blobs(temps, dt, [(*box, 0.9, 0)], {0}, depth, K.fx, [])
    assert len(blobs) == 1
    return blobs[0]


def test_smoke_with_nan_depth_at_its_base_has_finite_pixel_and_real_temperature():
    K, sc, box = _plume_scene()
    depth = sc['depth'].copy()
    u, y2 = int((box[0] + box[2]) / 2), int(box[3])
    depth[y2 + 1:y2 + 12, u - 2:u + 3] = np.nan     # 밑동만 깊이가 비었다 (박스 아랫변은 보임)
    b = _smoke_blob(depth, box, K)
    assert math.isfinite(b.u) and math.isfinite(b.v) and math.isfinite(b.mean_dt_k)
    assert b.peak_c == 20.0 and (b.peak_u, b.peak_v) != (0, 0)
    assert not b.core_mask.any()             # 위치는 정하지 않는다


def test_smoke_whose_lower_half_has_no_ground_near_the_base_still_measures_its_box():
    K, sc, box = _plume_scene()
    depth = sc['depth'].copy()
    y_mid = int((box[1] + box[3]) / 2)
    depth[y_mid:, :] = np.inf               # 박스 아래 절반이 모두 무효 (하늘·구멍)
    b = _smoke_blob(depth, box, K)
    assert math.isfinite(b.u) and math.isfinite(b.v)
    assert b.peak_c == 20.0 and (b.peak_u, b.peak_v) != (0, 0)


# 3 ---------------------------------------------------------------------------
def test_capture_verify_target_outside_the_image_is_not_measured():
    K = make_intrinsics()
    temps = np.full((K.height, K.width), 20.0, np.float32)
    # 카메라 앞 2 m, 화면 오른쪽 바깥 (u ~ 320 + 457 * 1.5 / 2 > 640)
    m, note = measure_target(temps, 20.0, np.array([1.5, 0.0, 2.0]), K, 0.3)
    assert m is None and note.startswith('OUT_OF_FOV: ') and 'u=' in note


def test_capture_verify_target_inside_the_image_is_measured():
    K = make_intrinsics()
    temps = np.full((K.height, K.width), 20.0, np.float32)
    temps[240, 400] = 300.0
    p = np.array([(400 - K.cx) / K.fx * 2.0, 0.0, 2.0])
    m, note = measure_target(temps, 20.0, p, K, 0.3)
    assert m is not None and m.peak_c == 300.0 and m.method == 'projected' and note == ''


def test_capture_verify_target_behind_the_camera_is_not_measured():
    K = make_intrinsics()
    temps = np.full((K.height, K.width), 20.0, np.float32)
    m, note = measure_target(temps, 20.0, np.array([0.0, 0.0, -1.0]), K, 0.3)
    assert m is None and note.startswith('BEHIND_CAMERA: ')


def test_capture_verify_roi_without_valid_pixels_has_its_own_code():
    K = make_intrinsics()
    temps = np.full((K.height, K.width), np.nan, np.float32)
    m, note = measure_target(temps, 20.0, np.array([0.0, 0.0, 2.0]), K, 0.3)
    assert m is None and note.startswith('NO_VALID_PIXELS: ')


def test_capture_verify_failures_start_with_a_known_code():
    """미션이 message 앞의 코드로 재시도 여부를 정한다 (굴착 서비스의 'OBSTRUCTION: ...' 와 같은 방식)."""
    core = SpecAdapterCore()
    common = dict(mission_id='m1', suspect_xyz=(2.0, 0.0, 0.0), max_temp_c=50.0, peak_dt_k=30.0,
                  rgb_path='/tmp/r.jpg', thermal_path='/tmp/t.jpg', frame_stamp=1.0)
    ok, _, msg, _ = core.handle_capture_verify(mode='DIG', **common)
    assert not ok and msg.startswith('BAD_MODE: ')
    ok, _, msg, _ = core.handle_capture_verify(mode='AFTER_EXCAVATE', measurement_method='frame_max',
                                               **common)
    assert not ok and msg.startswith('NOT_PROJECTED: ')
    for code in ('BAD_MODE', 'NOT_PROJECTED', 'SAME_FRAME', 'OUT_OF_FOV', 'BEHIND_CAMERA',
                 'NO_VALID_PIXELS', 'NO_FRAME', 'STALE_FRAME', 'NO_CAMERA', 'NO_TF', 'SNAPSHOT_FAILED'):
        assert code in VERIFY_ERROR_CODES


def test_smoke_behind_a_ridge_is_not_paired_with_heat_in_front_of_it():
    """밑동 깊이로 거른 영역이 비어도(밑동이 능선 뒤), 능선 앞 땅의 열을 이 연기의 열원으로 삼지 않는다.
    온도는 박스 아래 절반으로 재되, 짝짓기는 거른 영역으로만 한다."""
    from ember_vision.detection import Blob
    H, W, fx = 480, 640, 457.0
    depth = np.full((H, W), 2.0, np.float32)
    depth[:180] = 6.0                                  # 180 줄 위는 능선 너머 먼 땅
    temps = np.full((H, W), 20.0, np.float32)
    core = np.zeros((H, W), bool)
    core[236:245, 316:325] = True                      # 능선 앞(2 m) 땅의 다른 열
    temps[core] = 60.0
    hot = Blob(u=320.0, v=240.0, peak_u=320, peak_v=240, area_px=81, peak_c=60.0, peak_dt_k=40.0,
               mean_dt_k=40.0, bbox=(316, 236, 9, 9), core_mask=core)
    blobs = smoke_boxes_to_blobs(temps, temps - 20.0, [(280, 120, 360, 260, 0.9, 0)], {0},
                                 depth, fx, [hot])
    smoke = [b for b in blobs if b.score is not None]
    assert len(smoke) == 1 and smoke[0].source == 'smoke' and not smoke[0].core_mask.any()
    assert math.isfinite(smoke[0].u) and math.isfinite(smoke[0].v)
    assert hot in blobs                                # 짝이 안 된 열원은 따로 보고된다


def test_capture_verify_depth_gate_ignores_far_hot_pixels_inside_the_roi():
    """가까이 서면 ROI 가 커져 뒤쪽 먼 열원이 들어온다. 깊이 게이트가 있으면 목표 깊이의 픽셀만 잰다."""
    K = make_intrinsics()
    temps = np.full((K.height, K.width), 20.0, np.float32)
    depth = np.full((K.height, K.width), 1.0, np.float32)
    temps[200:210, 300:310] = 285.0      # 목표 뒤 4.5 m 의 먼 열원 (같은 화면 위치)
    depth[200:210, 300:310] = 4.5
    p = np.array([0.0, 0.0, 1.0])        # 목표: 카메라 앞 1 m, 식은 자리
    ungated, _ = measure_target(temps, 20.0, p, K, 0.3)
    gated, note = measure_target(temps, 20.0, p, K, 0.3, depth, 0.5)
    assert ungated.peak_c == 285.0       # 이전 동작: 먼 열원이 섞인다
    assert note == '' and gated.peak_c < 30.0


def test_capture_verify_depth_gate_keeps_the_target_heat():
    K = make_intrinsics()
    temps = np.full((K.height, K.width), 20.0, np.float32)
    depth = np.full((K.height, K.width), 1.0, np.float32)
    temps[238:242, 318:322] = 285.0      # 목표 위치에 아직 남은 열
    m, note = measure_target(temps, 20.0, np.array([0.0, 0.0, 1.0]), K, 0.3, depth, 0.5)
    assert note == '' and m.peak_c == 285.0


def test_capture_verify_depth_gate_without_depth_or_gate_is_unchanged():
    K = make_intrinsics()
    temps = np.full((K.height, K.width), 20.0, np.float32)
    temps[200, 300] = 285.0
    p = np.array([0.0, 0.0, 1.0])
    assert measure_target(temps, 20.0, p, K, 0.3, None, 0.5)[0].peak_c == 285.0
    assert measure_target(temps, 20.0, p, K, 0.3, np.full(temps.shape, 4.5, np.float32), 0.0)[0].peak_c == 285.0


def test_capture_verify_depth_gate_with_no_pixel_at_target_depth_is_no_valid_pixels():
    K = make_intrinsics()
    temps = np.full((K.height, K.width), 20.0, np.float32)
    depth = np.full((K.height, K.width), np.nan, np.float32)
    m, note = measure_target(temps, 20.0, np.array([0.0, 0.0, 1.0]), K, 0.3, depth, 0.5)
    assert m is None and note.startswith('NO_VALID_PIXELS: ')
