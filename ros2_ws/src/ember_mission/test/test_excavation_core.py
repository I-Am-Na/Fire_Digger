"""후진 견인 굴착 FSM(excavation_core.py) 및 2-Link 해석적 IK 단위 테스트.
역할: ROS 2·Isaac Sim 없이 상태 전이, 리치/후방깊이/장애물/기울기/정체/타임아웃/취소 및 IK를 검증한다.
연동: ember_mission.excavation_core (pytest).
"""

import math
import pytest

from ember_mission.excavation_core import (
    ExcavationConfig,
    ExcavationFSM,
    RobotSnapshot,
    map_point_to_base_link,
    solve_spot_arm_2link_ik,
)


def _snap(**kwargs) -> RobotSnapshot:
    defaults = dict(
        x=0.0, y=0.0, z=0.55,
        roll_deg=0.0, pitch_deg=0.0, yaw_rad=0.0,
        lin_vel_x=0.0, back_clear_dist_m=2.0,
        arm_state="STOWED", arm_max_error_rad=0.02,
    )
    defaults.update(kwargs)
    return RobotSnapshot(**defaults)


def test_normal_excavation_flow_and_expose_trigger():
    cfg = ExcavationConfig(drag_speed_mps=0.15, expose_trigger_dist_m=0.25, retract_stop_hold_sec=0.30)
    fsm = ExcavationFSM(cfg)
    assert fsm.start((0.65, 0.0, 0.0), 0.05, 0.50, 15.0, _snap()) is None
    assert fsm.phase == "POSITIONING"

    # 팔 하강 중
    out = fsm.step(0.05, _snap(arm_state="POSITIONING"))
    assert out.phase == "POSITIONING" and out.cmd_vel_x == 0.0 and out.arm_cmd == "POSITION"

    # 팔 접지 완료 → DIGGING 진입
    out = fsm.step(0.05, _snap(arm_state="PLANTED"))
    assert out.phase == "DIGGING" and out.cmd_vel_x == pytest.approx(-0.15) and out.arm_cmd == "HOLD"

    # 후진 0.25m 도달 시 expose 1회 트리거
    out1 = fsm.step(0.05, _snap(x=-0.26, lin_vel_x=-0.15, arm_state="PLANTED"))
    assert out1.phase == "DIGGING" and out1.trigger_expose is True
    out2 = fsm.step(0.05, _snap(x=-0.35, lin_vel_x=-0.15, arm_state="PLANTED"))
    assert out2.trigger_expose is False

    # 목표 거리 0.50m 도달 → RETRACTING 진입 (먼저 0.3s 정지)
    out = fsm.step(0.05, _snap(x=-0.51, lin_vel_x=-0.15, arm_state="PLANTED"))
    assert out.phase == "RETRACTING" and out.cmd_vel_x == 0.0 and out.arm_cmd is None

    # 0.30s 경과 후 RETRACT 명령 → STOWED 시 성공 종료
    for _ in range(6):
        out = fsm.step(0.05, _snap(x=-0.51, lin_vel_x=0.0, arm_state="RETRACTING"))
    assert out.arm_cmd == "RETRACT"
    out = fsm.step(0.05, _snap(x=-0.51, lin_vel_x=0.0, arm_state="STOWED"))
    assert out.done is True and out.success is True and out.error_code == ""
    assert out.dragged_distance_m >= 0.50


def test_out_of_reach_precheck():
    fsm = ExcavationFSM(ExcavationConfig())
    # 너무 가까움 (0.4m < 0.52m)
    res = fsm.start((0.4, 0.0, 0.0), 0.05, 0.5, 15.0, _snap())
    assert res is not None and res.done and res.error_code == "OUT_OF_REACH"
    # 측면 초과 (|y|=0.5 > 0.35m)
    res2 = fsm.start((0.65, 0.5, 0.0), 0.05, 0.5, 15.0, _snap())
    assert res2 is not None and res2.done and res2.error_code == "OUT_OF_REACH"
    # 로봇 yaw 90도 회전 시 (0.0, 0.65)은 정면 0.65m → 통과
    assert fsm.start((0.0, 0.65, 0.0), 0.05, 0.5, 15.0, _snap(yaw_rad=math.pi / 2)) is None


def _run_until_done(fsm: ExcavationFSM, snap: RobotSnapshot, max_steps: int = 20):
    out = None
    for _ in range(max_steps):
        out = fsm.step(0.05, snap)
        if out.done:
            return out
    return out


def test_back_blocked_precheck_and_during_digging():
    fsm = ExcavationFSM(ExcavationConfig())
    # 사전 검증 실패 (0.6 < 0.5 + 0.3)
    res = fsm.start((0.65, 0.0, 0.0), 0.05, 0.5, 15.0, _snap(back_clear_dist_m=0.6))
    assert res is not None and res.error_code == "BACK_BLOCKED"

    # 굴착 중 후방 장애물 감지
    assert fsm.start((0.65, 0.0, 0.0), 0.05, 0.5, 15.0, _snap(back_clear_dist_m=2.0)) is None
    fsm.step(0.05, _snap(arm_state="PLANTED"))
    out = fsm.step(0.05, _snap(x=-0.1, lin_vel_x=-0.15, back_clear_dist_m=0.30, arm_state="PLANTED"))
    assert out.phase == "RETRACTING" and out.cmd_vel_x == 0.0
    out = _run_until_done(fsm, _snap(x=-0.1, arm_state="STOWED"))
    assert out.done and not out.success and out.error_code == "BACK_BLOCKED"


def test_obstruction_by_joint_error_and_stall():
    cfg = ExcavationConfig(arm_error_rad_limit=0.25, stall_speed_mps=0.03, stall_duration_sec=1.2)
    # 1) 관절 오차 초과
    fsm = ExcavationFSM(cfg)
    fsm.start((0.65, 0.0, 0.0), 0.05, 0.5, 15.0, _snap())
    fsm.step(0.05, _snap(arm_state="PLANTED"))
    out = fsm.step(0.05, _snap(x=-0.05, lin_vel_x=-0.15, arm_state="PLANTED", arm_max_error_rad=0.31))
    assert out.phase == "RETRACTING" and out.cmd_vel_x == 0.0
    out = _run_until_done(fsm, _snap(arm_state="STOWED"))
    assert out.done and out.error_code == "OBSTRUCTION" and out.message.startswith("OBSTRUCTION:")

    # 2) 후진 정체(stall >= 1.2s)
    fsm2 = ExcavationFSM(cfg)
    fsm2.start((0.65, 0.0, 0.0), 0.05, 0.5, 15.0, _snap())
    fsm2.step(0.05, _snap(arm_state="PLANTED"))
    for _ in range(25):  # 25 * 0.05 = 1.25s
        out = fsm2.step(0.05, _snap(x=-0.02, lin_vel_x=-0.01, arm_state="PLANTED"))
        if out.phase == "RETRACTING":
            break
    assert out.phase == "RETRACTING" and out.cmd_vel_x == 0.0
    out = _run_until_done(fsm2, _snap(arm_state="STOWED"))
    assert out.done and out.error_code == "OBSTRUCTION"


def test_tip_risk_timeout_and_cancel():
    # TIP_RISK
    fsm = ExcavationFSM(ExcavationConfig(max_tilt_deg=28.0))
    fsm.start((0.65, 0.0, 0.0), 0.05, 0.5, 15.0, _snap())
    out = fsm.step(0.05, _snap(pitch_deg=30.5, arm_state="POSITIONING"))
    assert out.phase == "RETRACTING" and out.cmd_vel_x == 0.0
    out = _run_until_done(fsm, _snap(arm_state="STOWED"))
    assert out.done and out.error_code == "TIP_RISK"

    # CANCELED
    fsm2 = ExcavationFSM(ExcavationConfig())
    fsm2.start((0.65, 0.0, 0.0), 0.05, 0.5, 15.0, _snap())
    fsm2.step(0.05, _snap(arm_state="PLANTED"))
    out = fsm2.step(0.05, _snap(arm_state="PLANTED"), cancel_requested=True)
    assert out.phase == "RETRACTING" and out.cmd_vel_x == 0.0
    out = _run_until_done(fsm2, _snap(arm_state="STOWED"))
    assert out.done and out.error_code == "CANCELED"

    # TIMEOUT
    fsm3 = ExcavationFSM(ExcavationConfig())
    fsm3.start((0.65, 0.0, 0.0), 0.05, 0.5, 0.2, _snap())
    out = fsm3.step(0.25, _snap(arm_state="POSITIONING"))
    assert out.phase == "RETRACTING"
    out = _run_until_done(fsm3, _snap(arm_state="STOWED"))
    assert out.done and out.error_code == "TIMEOUT"


def test_2link_analytical_ik_and_pitch_compensation():
    j_flat = solve_spot_arm_2link_ik((0.80, 0.0, -0.52), robot_pitch_rad=0.0)
    j_left = solve_spot_arm_2link_ik((0.80, 0.20, -0.52), robot_pitch_rad=0.0)
    j_slope = solve_spot_arm_2link_ik((0.80, 0.0, -0.52), robot_pitch_rad=math.radians(15.0))

    assert abs(j_flat["sh0"]) < 1e-6
    assert j_left["sh0"] > 0.2
    # 로봇이 앞으로 15도 숙이면 손목 피치(wr0)가 보상 방향으로 변해야 함
    assert abs(j_slope["wr0"] - j_flat["wr0"]) == pytest.approx(math.radians(15.0), abs=1e-4)
    # 좌표 변환 검사
    bx, by, bz = map_point_to_base_link((1.0, 1.0, 0.0), 1.0, 0.2, 0.5, math.pi / 2)
    assert bx == pytest.approx(0.8, abs=1e-5) and by == pytest.approx(0.0, abs=1e-5)


def test_digging_heading_hold_corrects_yaw_drift():
    cfg = ExcavationConfig(heading_hold_kp=1.0, heading_hold_max_wz=0.30)
    fsm = ExcavationFSM(cfg)
    assert fsm.start((0.65, 0.0, 0.0), 0.05, 0.50, 15.0, _snap(yaw_rad=0.0)) is None

    # PLANTED 시점 yaw=0.0을 기준 헤딩으로 기록
    out0 = fsm.step(0.05, _snap(yaw_rad=0.0, arm_state="PLANTED"))
    assert out0.phase == "DIGGING" and out0.cmd_vel_wz == pytest.approx(0.0)

    # 마찰로 로봇이 +0.15 rad 틀어지면 음수(-) 각속도로 원래 방향 복귀 보정
    out_pos = fsm.step(0.05, _snap(x=-0.10, lin_vel_x=-0.15, yaw_rad=0.15, arm_state="PLANTED"))
    assert out_pos.phase == "DIGGING" and out_pos.cmd_vel_wz == pytest.approx(-0.15)

    # 크게 틀어지면 max_wz(0.30)로 클램프
    out_clamp = fsm.step(0.05, _snap(x=-0.20, lin_vel_x=-0.15, yaw_rad=-0.80, arm_state="PLANTED"))
    assert out_clamp.cmd_vel_wz == pytest.approx(0.30)


def test_reach_range_covers_approach_acceptance_band():
    """정밀 정렬 인정 범위(standoff 0.65 ± 0.12 m, 방향 ±8°)의 모든 정지 자세가 굴착 리치 안에 들어와야 한다 (데드존 없음)."""
    import math as _m
    from ember_mission.excavation_core import ExcavationConfig, map_point_to_base_link
    from ember_mission.mission_core import MissionConfig
    cfg = ExcavationConfig()
    standoff = MissionConfig().approach_standoff_m
    tol, yaw_tol = 0.12, _m.radians(8.0)
    target = (0.0, 0.0, 0.0)
    for d in (standoff - tol, standoff, standoff + tol):
        for side in (-tol, 0.0, tol):
            for dyaw in (-yaw_tol, 0.0, yaw_tol):
                # 목표를 향해(+x) 선 로봇: 목표에서 -x 방향 d, 횡 오차 side 를 허용 오차 원 안으로 제한
                off = _m.hypot(d - standoff, side)
                if off > tol + 1e-9:
                    continue
                bx, by, _ = map_point_to_base_link(target, -d, side, 0.0, dyaw)
                assert cfg.reach_min_m <= bx <= cfg.reach_max_m + 1e-9, (d, side, dyaw, bx)
                assert abs(by) <= cfg.lateral_max_m, (d, side, dyaw, by)


def test_retract_timeout_retries_once_and_fails_if_not_stowed():
    """RETRACTING 중 STOWED를 못 받으면 중간에 1회 재전송 후 타임아웃 시 success=False(RETRACT_TIMEOUT)로 실패."""
    cfg = ExcavationConfig(retract_stop_hold_sec=0.30, retract_timeout_sec=2.0)
    fsm = ExcavationFSM(cfg)
    assert fsm.start((0.65, 0.0, 0.0), 0.05, 0.50, 15.0, _snap()) is None
    fsm.step(0.05, _snap(arm_state="PLANTED"))
    # 목표 견인 거리 도달 → RETRACTING 진입
    out = fsm.step(0.05, _snap(x=-0.51, lin_vel_x=-0.15, arm_state="PLANTED"))
    assert out.phase == "RETRACTING"

    retries = 0
    for _ in range(50):
        out = fsm.step(0.05, _snap(x=-0.51, lin_vel_x=0.0, arm_state="RETRACTING"))
        if out.retract_retry:
            retries += 1
        if out.done:
            break

    assert retries == 1
    assert out.done is True
    assert out.success is False
    assert out.error_code == "TIMEOUT"
    assert "RETRACT_TIMEOUT" in out.message


def test_retract_timeout_after_obstruction_preserves_code_and_marks_retract_timeout():
    """OBSTRUCTION 이후 RETRACTING도 타임아웃되면 원래 error_code를 유지하되 message에 RETRACT_TIMEOUT을 기록."""
    cfg = ExcavationConfig(retract_stop_hold_sec=0.20, retract_timeout_sec=1.0)
    fsm = ExcavationFSM(cfg)
    assert fsm.start((0.65, 0.0, 0.0), 0.05, 0.50, 15.0, _snap()) is None
    fsm.step(0.05, _snap(arm_state="PLANTED"))
    out = fsm.step(0.05, _snap(x=-0.05, lin_vel_x=-0.15, arm_state="OBSTRUCTED"))
    assert out.phase == "RETRACTING"

    for _ in range(30):
        out = fsm.step(0.05, _snap(x=-0.05, lin_vel_x=0.0, arm_state="OBSTRUCTED"))
        if out.done:
            break

    assert out.done is True
    assert out.success is False
    assert out.error_code == "OBSTRUCTION"
    assert "RETRACT_TIMEOUT" in out.message
