"""미션 매니저 순수 상태/의사결정 로직 모듈 (ROS 2 비의존).
역할: 2단계 굴착(1차 얕은 쓸기 → 온도 상승+잔불 미노출 시 2차 강한 파기) 의사결정,
      접근 목표 포즈 계산 및 /mission/state JSON 페이로드 생성을 담당한다.
연동: mission_manager_node.py, docs/INTERFACE_SPEC.md (/mission/command, /mission/state, /vision/capture_verify).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from typing import Any, Optional


VALID_MISSION_STATES = ("IDLE", "PATROL", "APPROACH", "EXCAVATE", "VERIFY")
VALID_END_REASONS = (None, "COMPLETED", "STOPPED", "FAILED")


@dataclass
class MissionConfig:
    approach_standoff_m: float = 0.80        # INTERFACE_SPEC 1.3절: 0.70 ~ 0.85 m
    shallow_dig_depth_m: float = 0.05        # 1차: 표층 낙엽·재 얕은 쓸기
    deep_dig_depth_m: float = 0.15           # 2차: 힘 더 실어 부엽토 깊은 파기
    temp_rise_threshold_c: float = 5.0       # 1차 후 미노출 시 2차 진입 최소 온도 상승폭 (°C)
    excavate_timeout_sec: float = 15.0
    verify_timeout_sec: float = 5.0
    use_navigate_to_pose: bool = True
    reapproach_before_second_dig: bool = True  # 1차 후진 굴착 후 2차 전 1차 진입 포즈로 재정렬(방식 A)


def utc_now_iso() -> str:
    """UTC ISO 8601 타임스탬프 문자열 반환."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def compute_approach_pose(
    robot_xy: tuple[float, float],
    suspect_xyz: tuple[float, float, float],
    standoff_m: float = 0.80,
) -> tuple[float, float, float]:
    """로봇 위치에서 의심 열원 정면 standoff_m 거리(0.70~0.85m)의 접근 포즈 (x, y, yaw) 계산."""
    dx = suspect_xyz[0] - robot_xy[0]
    dy = suspect_xyz[1] - robot_xy[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return (suspect_xyz[0] - standoff_m, suspect_xyz[1], 0.0)
    ux, uy = dx / dist, dy / dist
    yaw = math.atan2(dy, dx)
    goal_x = suspect_xyz[0] - ux * standoff_m
    goal_y = suspect_xyz[1] - uy * standoff_m
    return (goal_x, goal_y, yaw)


def select_second_approach_pose(
    first_approach_pose: Optional[tuple[float, float, float]],
    current_robot_xy: tuple[float, float],
    suspect_xyz: tuple[float, float, float],
    standoff_m: float = 0.80,
    reuse_first_pose: bool = True,
) -> tuple[float, float, float]:
    """2차 굴착 전 재접근 목표 포즈를 결정한다.

    방식 A(reuse_first_pose=True, 기본값): 1차 접근 포즈를 재사용해 검증된 후방 공간과
    동일 굴착 라인으로 3자유도(vx, vy, wz) 복귀한다.
    방식 B(reuse_first_pose=False): 현재 로봇 위치 기준으로 최단 접근 포즈를 재계산한다.
    """
    if reuse_first_pose and first_approach_pose is not None:
        return first_approach_pose
    return compute_approach_pose(current_robot_xy, suspect_xyz, standoff_m=standoff_m)


def decide_after_first_excavation(
    before_temp_c: float,
    after_temp_c: float,
    verified: bool,
    temp_rise_threshold_c: float = 5.0,
) -> tuple[str, str]:
    """1차 굴착 후 재검증 결과를 바탕으로 다음 행동을 결정한다.

    Returns:
        ("CONFIRMED" | "RETRY_DEEPER" | "ABORT_NO_EMBER", 사유 메시지)
    """
    if verified:
        return (
            "CONFIRMED",
            f"Ember exposed after 1st shallow excavation ({after_temp_c:.1f}C)",
        )

    delta_t = after_temp_c - before_temp_c
    if delta_t >= temp_rise_threshold_c:
        return (
            "RETRY_DEEPER",
            f"Temp rose +{delta_t:.1f}C (>= {temp_rise_threshold_c:.1f}C) but ember not yet exposed; retrying deeper",
        )

    return (
        "ABORT_NO_EMBER",
        f"Unverified and temp rise insufficient ({delta_t:+.1f}C < +{temp_rise_threshold_c:.1f}C)",
    )


def build_mission_state_payload(
    mission_id: Optional[str],
    state: str,
    reason: Optional[str],
    current_waypoint_index: int,
    total_waypoints: int,
    updated_at: Optional[str] = None,
) -> dict[str, Any]:
    """INTERFACE_SPEC 2.3절 /mission/state JSON 페이로드 생성."""
    if state not in VALID_MISSION_STATES:
        raise ValueError(f"Invalid MissionState: {state}")
    if reason not in VALID_END_REASONS:
        raise ValueError(f"Invalid MissionEndReason: {reason}")
    return {
        "mission_id": mission_id,
        "state": state,
        "reason": reason,
        "current_waypoint_index": int(current_waypoint_index),
        "total_waypoints": int(total_waypoints),
        "updated_at": updated_at or utc_now_iso(),
    }


def parse_mission_command(raw_json: str) -> Optional[dict[str, Any]]:
    """/mission/command JSON 문자열 파싱 및 유효성 검사."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    cmd = data.get("command")
    if cmd not in ("START", "STOP"):
        return None
    waypoints = data.get("waypoints", [])
    if not isinstance(waypoints, list):
        return None
    return {
        "mission_id": data.get("mission_id"),
        "command": cmd,
        "waypoints": waypoints,
    }


def parse_ember_detected(raw_json: str) -> Optional[dict[str, Any]]:
    """/ember/detected JSON 문자열 파싱."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("stage") not in ("suspect", "confirmed"):
        return None
    for key in ("x", "y", "z"):
        if key not in data:
            return None
    return data
