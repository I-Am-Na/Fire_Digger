"""mission_core 순수 로직 단위 테스트.
역할: 2단계 굴착 의사결정(노출 확정 / 온도 상승 재굴착 / 비잔불 종료), 접근 포즈, 스펙 페이로드를 검증한다.
연동: ember_mission/mission_core.py.
"""

import json
import math

from ember_mission.mission_core import (
    build_mission_state_payload,
    compute_approach_pose,
    decide_after_first_excavation,
    parse_ember_detected,
    parse_mission_command,
    select_second_approach_pose,
)


def test_decide_confirmed_on_first():
    decision, msg = decide_after_first_excavation(
        before_temp_c=70.0,
        after_temp_c=310.0,
        verified=True,
        temp_rise_threshold_c=5.0,
    )
    assert decision == "CONFIRMED"
    assert "1st" in msg


def test_decide_retry_deeper_when_temp_rises_and_unverified():
    decision, _ = decide_after_first_excavation(
        before_temp_c=72.0,
        after_temp_c=77.5,
        verified=False,
        temp_rise_threshold_c=5.0,
    )
    assert decision == "RETRY_DEEPER"


def test_decide_abort_when_temp_rise_insufficient():
    decision, _ = decide_after_first_excavation(
        before_temp_c=72.0,
        after_temp_c=75.0,
        verified=False,
        temp_rise_threshold_c=5.0,
    )
    assert decision == "ABORT_NO_EMBER"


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


def test_select_second_approach_pose_option_a_and_b():
    suspect = (5.0, 2.0, 0.0)
    first_pose = compute_approach_pose((3.0, 2.0), suspect, standoff_m=0.80)  # (4.20, 2.00, 0.0)
    drifted_xy = (3.75, 1.70)

    # 방식 A: 마찰로 휘어진 현재 위치와 무관하게 1차 진입 포즈를 그대로 재사용
    pose_a = select_second_approach_pose(first_pose, drifted_xy, suspect, standoff_m=0.80, reuse_first_pose=True)
    assert pose_a == first_pose

    # 방식 B: 현재 위치 기준으로 새 접근 포즈 재계산
    pose_b = select_second_approach_pose(first_pose, drifted_xy, suspect, standoff_m=0.80, reuse_first_pose=False)
    assert not math.isclose(pose_b[1], first_pose[1], abs_tol=1e-2)
    assert math.isclose(math.hypot(suspect[0] - pose_b[0], suspect[1] - pose_b[1]), 0.80, abs_tol=1e-6)
