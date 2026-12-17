"""mission_core 순수 로직 단위 테스트.
역할: 지중 잔불 반복 굴착 의사결정(노출 확정 / 재굴착 / 최대 횟수 종료), 회차별 깊이, 접근·관측 포즈, 스펙 페이로드를 검증한다.
연동: ember_mission/mission_core.py.
"""

import json
import math

from ember_mission.mission_core import (
    pick_relocated_target,
    MissionConfig,
    build_mission_state_payload,
    classify_verify_error,
    compute_approach_pose,
    compute_view_pose,
    decide_after_excavation,
    dig_depth_for_attempt,
    is_critical_excavation_failure,
    parse_ember_detected,
    parse_mission_command,
)


def test_decide_confirmed_when_exposed():
    decision, msg = decide_after_excavation(verified=True, attempt=1, max_attempts=3)
    assert decision == "CONFIRMED"
    assert "#1" in msg


def test_decide_retry_until_max_then_give_up():
    assert decide_after_excavation(False, 1, 3)[0] == "RETRY"
    assert decide_after_excavation(False, 2, 3)[0] == "RETRY"
    assert decide_after_excavation(False, 3, 3)[0] == "GIVE_UP"
    assert decide_after_excavation(True, 3, 3)[0] == "CONFIRMED"
    assert decide_after_excavation(False, 1, 1)[0] == "GIVE_UP"


def test_dig_depth_shallow_first_then_deep():
    assert dig_depth_for_attempt(1, 0.05, 0.15) == 0.05
    assert dig_depth_for_attempt(2, 0.05, 0.15) == 0.15
    assert dig_depth_for_attempt(3, 0.05, 0.15) == 0.15


def test_view_pose_on_same_dig_line_behind_approach_pose():
    suspect = (5.0, 2.0, 0.3)
    dig_pose = compute_approach_pose((3.0, 0.0), suspect, standoff_m=0.80)
    vx, vy, vyaw = compute_view_pose(dig_pose, suspect, view_standoff_m=1.50)
    assert math.isclose(math.hypot(suspect[0] - vx, suspect[1] - vy), 1.50, abs_tol=1e-6)
    assert math.isclose(vyaw, dig_pose[2], abs_tol=1e-9)              # 같은 방향(목표 정면)
    # 관측 포즈는 굴착 포즈 뒤쪽(굴착 견인으로 지나온 라인) 0.7 m
    assert math.isclose(math.hypot(dig_pose[0] - vx, dig_pose[1] - vy), 0.70, abs_tol=1e-6)
    assert math.isclose(math.atan2(suspect[1] - vy, suspect[0] - vx), vyaw, abs_tol=1e-9)


def test_view_pose_keeps_target_inside_level_front_camera_fov():
    """수평 전방 카메라(몸통 앞 0.45 m, 지면 위 ~0.55 m, 수직 FOV ±33.2°) 기준으로 관측 거리 검증."""
    cfg = MissionConfig()
    cam_fwd, cam_h, half_vfov = 0.45, 0.55, math.radians(33.2)
    dig_depression = math.atan2(cam_h, cfg.approach_standoff_m - cam_fwd)
    view_depression = math.atan2(cam_h, cfg.view_standoff_m - cam_fwd)
    assert dig_depression > half_vfov                   # 굴착 위치에서는 시야 밖 → 굴착 전 촬영 불가
    assert view_depression < half_vfov - math.radians(4)  # 관측 위치에서는 ROI 여유를 두고 시야 안


def test_compute_approach_pose_standoff():
    gx, gy, gyaw = compute_approach_pose((0.0, 0.0), (2.0, 0.0, 0.0), standoff_m=0.80)
    assert math.isclose(gx, 1.20, abs_tol=1e-6)
    assert math.isclose(gy, 0.0, abs_tol=1e-6)
    assert math.isclose(gyaw, 0.0, abs_tol=1e-6)


def test_mission_state_payload_and_parsers():
    payload = build_mission_state_payload("m_1", "PATROL", None, 1, 3, updated_at="2026-12-14T00:00:00.000Z")
    assert payload["state"] == "PATROL"
    assert payload["reason"] is None

    cmd = parse_mission_command(json.dumps({"mission_id": "m_1", "command": "START", "waypoints": [{"x": 1.0, "y": 2.0, "yaw": None}]}))
    assert cmd is not None and cmd["command"] == "START"

    det = parse_ember_detected(json.dumps({"stage": "suspect", "x": 1.0, "y": 2.0, "z": 0.0}))
    assert det is not None and det["stage"] == "suspect"


def test_critical_excavation_failure_classification():
    assert is_critical_excavation_failure("TIMEOUT", "RETRACT_TIMEOUT: Arm did not confirm STOWED") is True
    assert is_critical_excavation_failure("OBSTRUCTION", "OBSTRUCTION: stuck; RETRACT_TIMEOUT: arm state=RETRACTING") is True
    assert is_critical_excavation_failure("TIMEOUT", "SIM_CLOCK_STALLED: /clock not advancing") is True
    # 순찰 재개 가능한 실패들
    assert is_critical_excavation_failure("TIP_RISK", "Tilt limit exceeded") is False
    assert is_critical_excavation_failure("OBSTRUCTION", "OBSTRUCTION: Robot stalled") is False
    assert is_critical_excavation_failure("BACK_BLOCKED", "Back clearance too small") is False
    assert is_critical_excavation_failure("OUT_OF_REACH", "Target out of reach") is False
    assert is_critical_excavation_failure("TIMEOUT", "ARM_STATUS_TIMEOUT: /excavate/arm_status never received") is False


def test_classify_verify_error_codes():
    assert classify_verify_error("NO_FRAME: No /thermal/image_raw frame received") == "RETRY_WAIT"
    assert classify_verify_error("STALE_FRAME: Thermal frame stale (age>2.0s)") == "RETRY_WAIT"
    assert classify_verify_error("SAME_FRAME: AFTER_EXCAVATE requires a newer thermal frame") == "RETRY_WAIT"
    assert classify_verify_error("NO_TF: TF lookup failed") == "RETRY_WAIT"
    assert classify_verify_error("NO_CAMERA: Camera intrinsics unavailable") == "RETRY_WAIT"
    assert classify_verify_error("OUT_OF_FOV: Suspect point is outside camera FOV") == "RETRY_REALIGN"
    assert classify_verify_error("BEHIND_CAMERA: Suspect point is behind camera") == "RETRY_REALIGN"
    assert classify_verify_error("NO_VALID_PIXELS: Projected ROI has no valid thermal pixels") == "RETRY_REALIGN"
    assert classify_verify_error("SNAPSHOT_FAILED: Failed to save") == "GIVE_UP"
    assert classify_verify_error("BAD_MODE: Unsupported mode") == "GIVE_UP"
    assert classify_verify_error("") == "GIVE_UP"


def test_spray_status_and_suppression_payload():
    from ember_mission.mission_core import build_suppression_payload, parse_spray_status
    assert parse_spray_status('{"request_id": "a", "state": "DONE"}', "a")["state"] == "DONE"
    assert parse_spray_status('{"request_id": "b", "state": "DONE"}', "a") is None
    assert parse_spray_status("[1]", "a") is None
    payload = build_suppression_payload("m", False, (1, 2, 0), 2)
    assert payload["status"] == "MANUAL_REQUIRED" and payload["attempts"] == 2


def test_pick_relocated_target_uses_hottest_near_detection():
    def det(x, y, peak):
        return {"p_map": [x, y, -0.6], "peak_c": peak}
    frames = [[det(0.75, -7.45, 285.0), det(0.9, -7.3, 120.0), det(3.0, -8.0, 300.0)]] * 3 + [[det(0.8, -7.4, 80.0)]]
    assert pick_relocated_target(frames, (0.79, -7.36, -0.6), 0.5, 100.0, 3) == (0.75, -7.45, -0.6)
    assert pick_relocated_target(frames[:2], (0.79, -7.36, -0.6), 0.5, 100.0, 3) is None
    assert pick_relocated_target([[det(0.8, -7.4, 80.0)]] * 5, (0.79, -7.36, -0.6), 0.5, 100.0, 3) is None
