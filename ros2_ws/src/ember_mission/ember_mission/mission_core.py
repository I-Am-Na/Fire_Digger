"""미션 매니저 순수 상태/의사결정 로직 모듈 (ROS 2 비의존).
역할: 노출 확인 뒤 물 분사 진압(최대 2회, 실패 시 사람 확인 필요), 지중 잔불 반복 굴착(굴착 → 관측 포즈로 후퇴·촬영 → 미노출 시 재접근·더 깊이 굴착, 최대 N회) 의사결정,
      접근·관측 목표 포즈 계산 및 /mission/state JSON 페이로드 생성을 담당한다.
연동: mission_manager_node.py, docs/INTERFACE_SPEC.md (/mission/command, /mission/state, /vision/capture_verify).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import statistics
import statistics
from typing import Any, Optional


VALID_MISSION_STATES = ("IDLE", "PATROL", "APPROACH", "EXCAVATE", "VERIFY", "SPRAY")
VALID_END_REASONS = (None, "COMPLETED", "STOPPED", "FAILED")


@dataclass
class MissionConfig:
    approach_standoff_m: float = 0.65        # INTERFACE_SPEC 1.3절: yaml 기본 0.48 ± 0.25 m 정지 = 굴착 서버 리치 0.22~0.90 m 이내
    view_standoff_m: float = 1.50            # 굴착 후 촬영 관측 거리: 전방 카메라(수평, 수직 FOV ±33°)에 목표가 들어오는 거리
    shallow_dig_depth_m: float = 0.05        # 1회차: 표층 낙엽·재 얕은 쓸기
    deep_dig_depth_m: float = 0.15           # 2회차 이후: 힘 더 실어 부엽토 깊은 파기
    max_excavation_attempts: int = 3         # 굴착→촬영 반복 최대 횟수 (미노출 시 종료)
    excavate_timeout_sec: float = 15.0
    verify_timeout_sec: float = 5.0
    verify_retry_wait_sec: float = 0.6       # 일시적 비전 오류(NO_FRAME/STALE_FRAME/SAME_FRAME/NO_TF) 재시도 대기(s)
    verify_max_retries: int = 2              # /vision/capture_verify 실패 시 최대 재시도 횟수
    clock_stall_sec: float = 3.0             # 실제 시간으로 이만큼 /clock 이 멈추면 대기를 타임아웃 처리 (0 이하면 감지 끔)
    excavate_cancel_wait_sec: float = 10.0   # STOP·타임아웃 시 굴착 서버 RETRACTING(팔 Stow) 완료 대기 상한 (서버 retract_timeout 6 s + 여유)
    use_navigate_to_pose: bool = True
    enable_suppression: bool = True          # 노출 확인 뒤 물 분사 진압
    max_spray_attempts: int = 2              # 조준·진압 실패 시 한 번 더
    spray_duration_sec: float = 6.0
    spray_accept_timeout_sec: float = 5.0    # 이 시간 안에 /spray/status 응답이 없으면 분사 불가
    spray_timeout_sec: float = 40.0          # 조준 + 분사 + 팔 접기 상한
    relocate_window_sec: float = 2.0         # 재분사 전 열원 위치를 다시 재는 시간
    relocate_radius_m: float = 0.5           # 처음 좌표에서 이 안의 열만 같은 열원으로 본다
    relocate_min_temp_c: float = 100.0       # 이보다 뜨거워야 아직 타는 열원
    relocate_min_frames: int = 3


def utc_now_iso() -> str:
    """UTC ISO 8601 타임스탬프 문자열 반환."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def compute_approach_pose(
    robot_xy: tuple[float, float],
    suspect_xyz: tuple[float, float, float],
    standoff_m: float = 0.80,
) -> tuple[float, float, float]:
    """로봇 위치에서 의심 열원 정면 standoff_m 거리(yaml 기본 0.48 m)의 접근 포즈 (x, y, yaw) 계산."""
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


def compute_view_pose(
    approach_pose: tuple[float, float, float],
    suspect_xyz: tuple[float, float, float],
    view_standoff_m: float = 1.50,
) -> tuple[float, float, float]:
    """굴착 후 촬영용 관측 포즈: 접근 포즈와 같은 방향(같은 굴착 라인)으로 목표 정면 view_standoff_m 지점.

    굴착 견인으로 이미 후진한 경로 위라 험지에서도 추가 후진 거리가 짧고 지형이 검증되어 있다.
    """
    yaw = approach_pose[2]
    return (
        suspect_xyz[0] - math.cos(yaw) * view_standoff_m,
        suspect_xyz[1] - math.sin(yaw) * view_standoff_m,
        yaw,
    )


def dig_depth_for_attempt(attempt: int, shallow_m: float = 0.05, deep_m: float = 0.15) -> float:
    """굴착 회차(1부터)별 깊이: 1회차 얕은 쓸기, 이후 깊은 긁기."""
    return shallow_m if attempt <= 1 else deep_m


def decide_after_excavation(verified: bool, attempt: int, max_attempts: int) -> tuple[str, str]:
    """굴착 후 촬영·재검증 결과로 다음 행동을 결정한다.

    Returns:
        ("CONFIRMED" | "RETRY" | "GIVE_UP", 사유 메시지)
    """
    if verified:
        return "CONFIRMED", f"Ember exposed after excavation #{attempt}"
    if attempt < max_attempts:
        return "RETRY", f"Not exposed after excavation #{attempt}; digging again ({attempt + 1}/{max_attempts})"
    return "GIVE_UP", f"Not exposed after {attempt} excavations (max {max_attempts})"


CRITICAL_EXCAVATION_MARKERS = ("RETRACT_TIMEOUT", "SIM_CLOCK_STALLED")
VERIFY_RETRY_WAIT_CODES = ("NO_FRAME", "STALE_FRAME", "SAME_FRAME", "NO_TF", "NO_CAMERA")
VERIFY_RETRY_REALIGN_CODES = ("OUT_OF_FOV", "BEHIND_CAMERA", "NO_VALID_PIXELS")


def pick_relocated_target(
    frames: list, old_xyz: tuple[float, float, float], radius_m: float, min_temp_c: float, min_frames: int,
) -> Optional[tuple[float, float, float]]:
    """/hotspot/detections 의 프레임별 detections 에서 아직 타는 열원의 위치를 다시 구한다.

    프레임마다 처음 좌표 radius_m 안에서 가장 뜨거운 것 하나를 골라 좌표별 중앙값을 낸다.
    min_frames 프레임 넘게 보이지 않으면 None.
    """
    picks = []
    for detections in frames:
        near = [d for d in detections
                if isinstance(d, dict) and d.get("p_map") and float(d.get("peak_c") or 0.0) >= min_temp_c
                and math.hypot(d["p_map"][0] - old_xyz[0], d["p_map"][1] - old_xyz[1]) <= radius_m]
        if near:
            picks.append(max(near, key=lambda d: float(d["peak_c"]))["p_map"])
    if not picks or len(picks) < min_frames:
        return None
    return tuple(round(float(statistics.median(p[i] for p in picks)), 3) for i in range(3))


def parse_spray_status(raw_json: str, request_id: str) -> Optional[dict[str, Any]]:
    """/spray/status 에서 이 요청의 상태만 꺼낸다. 다른 요청·깨진 JSON 은 None."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("request_id") != request_id or not isinstance(data.get("state"), str):
        return None
    return data


def build_suppression_payload(
    mission_id: str,
    suppressed: bool,
    xyz: tuple[float, float, float],
    attempts: int,
    max_temp_c: Optional[float] = None,
    rgb_path: str = "",
    thermal_path: str = "",
    message: str = "",
) -> dict[str, Any]:
    """INTERFACE_SPEC 2.8절 /ember/suppression JSON 페이로드."""
    return {
        "mission_id": mission_id,
        "status": "SUPPRESSED" if suppressed else "MANUAL_REQUIRED",
        "x": float(xyz[0]),
        "y": float(xyz[1]),
        "z": float(xyz[2]),
        "attempts": int(attempts),
        "max_temp_c": None if max_temp_c is None else float(max_temp_c),
        "rgb_path": rgb_path,
        "thermal_path": thermal_path,
        "message": message,
        "updated_at": utc_now_iso(),
    }


def is_critical_excavation_failure(error_code: str, message: str) -> bool:
    """팔 미복귀(RETRACT_TIMEOUT) 또는 시뮬레이터 정지(SIM_CLOCK_STALLED) 등 미션을 즉시 중단해야 하는 치명적 오류 여부.

    TIP_RISK·OBSTRUCTION·BACK_BLOCKED·OUT_OF_REACH는 팔이 STOWED로 복귀된 경우 해당 열원만 포기하고 순찰을 재개한다.
    """
    text = f"{error_code or ''} {message or ''}".upper()
    return any(marker in text for marker in CRITICAL_EXCAVATION_MARKERS)


def classify_verify_error(message: str) -> str:
    """/vision/capture_verify 실패 message('<CODE>: <detail>')를 분류한다.

    Returns:
        "RETRY_WAIT" | "RETRY_REALIGN" | "GIVE_UP"
    """
    if not message:
        return "GIVE_UP"
    code = str(message).split(":", 1)[0].strip().upper()
    if code in VERIFY_RETRY_WAIT_CODES:
        return "RETRY_WAIT"
    if code in VERIFY_RETRY_REALIGN_CODES:
        return "RETRY_REALIGN"
    return "GIVE_UP"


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
