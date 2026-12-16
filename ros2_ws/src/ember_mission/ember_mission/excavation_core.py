"""후진 견인 굴착(Drag-Rake) 순수 상태 머신(FSM) 및 2-Link 해석적 IK 모듈.
역할: ROS 2·Isaac Sim 비의존 순수 로직으로 리치/후방깊이/장애물/기울기/정체/취소 판단과
      Spot Arm 2-Link 해석적 IK(+roll/pitch 보정)를 계산한다.
연동: excavate_ember_server_node.py(ROS Action 서버), spot_arm_excavate_bridge.py(Isaac 브리지), pytest.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional


# prepare_spot.py 및 EXCAVATION_ROS2_GUIDE 1.4절과 동일한 STOW 각도 (rad)
STOW_DEG = {"sh0": 0.0, "sh1": -160.0, "el0": 167.0, "el1": 0.0, "wr0": -7.0, "wr1": 0.0, "f1x": 0.0}
STOW_RAD = {k: math.radians(v) for k, v in STOW_DEG.items()}


@dataclass
class ExcavationConfig:
    default_dig_depth_m: float = 0.15
    default_drag_distance_m: float = 0.50
    default_timeout_sec: float = 15.0
    drag_speed_mps: float = 0.15
    drag_ramp_sec: float = 0.8              # DIGGING 시작 시 0 → drag_speed_mps 소프트 스타트 램프업 시간 (s)
    reach_min_m: float = 0.52               # = (approach_standoff 0.65 - fine_pos_tolerance 0.12)·cos(8°)
    reach_max_m: float = 0.77               # = approach_standoff 0.65 + fine_pos_tolerance 0.12
    lateral_max_m: float = 0.35
    back_clear_margin_m: float = 0.30
    back_stop_dist_m: float = 0.35
    arm_error_rad_limit: float = 0.25
    stall_speed_mps: float = 0.03
    stall_duration_sec: float = 1.2
    max_tilt_deg: float = 28.0
    expose_trigger_dist_m: float = 0.25
    retract_stop_hold_sec: float = 0.30
    retract_timeout_sec: float = 6.0
    allow_missing_back_depth: bool = True
    heading_hold_kp: float = 0.8             # 후진 견인 중 마찰 편향 억제용 yaw 유지 게인
    heading_hold_max_wz: float = 0.30        # 후진 중 최대 보정 각속도 (rad/s)


@dataclass
class RobotSnapshot:
    """매 제어 주기(15~20Hz)마다 FSM에 전달되는 로봇·센서 스냅샷."""
    x: float
    y: float
    z: float
    roll_deg: float
    pitch_deg: float
    yaw_rad: float
    lin_vel_x: float
    back_clear_dist_m: Optional[float]
    arm_state: str               # "STOWED" | "POSITIONING" | "PLANTED" | "RETRACTING" | "OBSTRUCTED"
    arm_max_error_rad: float = 0.0


@dataclass
class StepOutput:
    """FSM 1스텝 실행 결과 (Action 피드백, /cmd_vel, 팔 명령, 완료 여부)."""
    phase: str                   # "POSITIONING" | "DIGGING" | "RETRACTING"
    progress: float
    cmd_vel_x: float
    cmd_vel_wz: float = 0.0
    arm_cmd: Optional[str] = None       # "POSITION" | "HOLD" | "RETRACT" | None
    retract_retry: bool = False         # RETRACTING 중간 재전송 트리거
    trigger_expose: bool = False
    done: bool = False
    success: bool = False
    error_code: str = ""
    message: str = ""
    dragged_distance_m: float = 0.0


def map_point_to_base_link(
    target_xyz: tuple[float, float, float],
    robot_x: float,
    robot_y: float,
    robot_z: float,
    robot_yaw: float,
) -> tuple[float, float, float]:
    """map 좌표계 목표점을 로봇 base_link 기준 (x_fwd, y_left, z_up)으로 변환."""
    dx = target_xyz[0] - robot_x
    dy = target_xyz[1] - robot_y
    dz = target_xyz[2] - robot_z
    c = math.cos(-robot_yaw)
    s = math.sin(-robot_yaw)
    bx = c * dx - s * dy
    by = s * dx + c * dy
    return (bx, by, dz)


def quat_to_rpy(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    """ROS 쿼터니언(x, y, z, w) → (roll_rad, pitch_rad, yaw_rad)."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def solve_spot_arm_2link_ik(
    target_base_xyz: tuple[float, float, float],
    robot_pitch_rad: float = 0.0,
    shoulder_offset_xyz: tuple[float, float, float] = (0.292, 0.0, 0.188),
    upper_arm_m: float = 0.338,
    forearm_plus_rake_m: float = 0.560,
    rake_pitch_target_rad: float = -1.15,
) -> dict[str, float]:
    """Spot Arm 2-Link 해석적 IK + 로봇 pitch 보정.

    Args:
        target_base_xyz: base_link 기준 갈퀴 끝단 목표 위치 (x 전방, y 좌측, z 상방, m).
        robot_pitch_rad: 로봇 본체 피치각(rad, 양수=기수 하강). 경사지 보정에 사용.
        shoulder_offset_xyz: base_link 기준 arm0_sh1 피벗 오프셋 (m).
        upper_arm_m: 상완(sh1 → el0) 유효 길이 L1 (m).
        forearm_plus_rake_m: 전완+손목+갈퀴(el0 → rake tip) 유효 길이 L2 (m).
        rake_pitch_target_rad: 지면 기준 갈퀴의 목표 기울기각 (음수=아래를 향함).

    Returns:
        7축 관절 목표 각도(rad) 딕셔너리 (sh0, sh1, el0, el1, wr0, wr1, f1x).
    """
    tx, ty, tz = target_base_xyz
    sx, sy, sz = shoulder_offset_xyz
    dx = tx - sx
    dy = ty - sy
    dz = tz - sz

    # 1) 수평 좌우 회전 (sh0)
    sh0 = math.atan2(dy, max(0.05, dx))
    sh0 = max(-1.2, min(1.2, sh0))

    # 2) 어깨 평면(r, dz)에서의 2-Link 코사인 법칙
    r = math.hypot(dx, dy)
    dist = math.hypot(r, dz)
    l1, l2 = upper_arm_m, forearm_plus_rake_m
    dist_clamped = max(abs(l1 - l2) + 0.03, min(l1 + l2 - 0.02, dist))

    # 팔꿈치 굽힘각 (el0 >= 0: 위로 꺾이는 elbow-up 구성이 지면 간섭에 안전)
    cos_el = (dist_clamped**2 - l1**2 - l2**2) / (2.0 * l1 * l2)
    cos_el = max(-1.0, min(1.0, cos_el))
    el0 = math.acos(cos_el)

    # 어깨 피치각 (Spot USD 규약: sh1 음수=위로 들림, 0=수평 전방, 양수=아래로 숙임)
    alpha = math.atan2(dz, max(1e-4, r))
    beta = math.atan2(l2 * math.sin(el0), l1 + l2 * math.cos(el0))
    # elbow-up: 상완이 목표선보다 위로 올라감 → z-up 기준 각도는 (alpha + beta)
    # Spot sh1 축(+Y 회전)에서는 양수가 아래(-Z), 음수가 위(+Z)이므로 부호 반전
    sh1 = -(alpha + beta)

    # 3) 손목 피치(wr0): 로봇 pitch까지 보상해 갈퀴가 지면에 일정 각도로 접지되도록 유지
    # 현재 전완의 월드 피치각 ≈ -(sh1 + el0) + robot_pitch_rad
    # 목표 갈퀴 각도 = rake_pitch_target_rad
    wr0 = -(rake_pitch_target_rad - (-(sh1 + el0) - robot_pitch_rad))

    # Spot Arm 관절 한계 클램핑 (rad)
    sh1 = max(math.radians(-175.0), min(math.radians(30.0), sh1))
    el0 = max(math.radians(5.0), min(math.radians(175.0), el0))
    wr0 = max(math.radians(-105.0), min(math.radians(105.0), wr0))

    return {
        "sh0": sh0,
        "sh1": sh1,
        "el0": el0,
        "el1": 0.0,
        "wr0": wr0,
        "wr1": 0.0,
        "f1x": 0.0,
    }


class ExcavationFSM:
    """후진 견인 굴착 상태 머신 (POSITIONING → DIGGING → RETRACTING)."""

    def __init__(self, cfg: ExcavationConfig):
        self.cfg = cfg
        self.phase = "IDLE"
        self.dig_depth_m = cfg.default_dig_depth_m
        self.drag_distance_m = cfg.default_drag_distance_m
        self.timeout_sec = cfg.default_timeout_sec
        self.target_map_xyz = (0.0, 0.0, 0.0)
        self.target_base_xyz = (0.8, 0.0, 0.0)

        self.elapsed_sec = 0.0
        self.dig_elapsed_sec = 0.0
        self.drag_start_xy: Optional[tuple[float, float]] = None
        self.drag_start_yaw: Optional[float] = None
        self.dragged_distance_m = 0.0
        self.expose_sent = False
        self.stall_accum_sec = 0.0
        self.retract_hold_accum_sec = 0.0
        self.retract_elapsed_sec = 0.0
        self.retract_cmd_sent = False
        self.retract_retry_sent = False

        self._pending_fail_code = ""
        self._pending_fail_msg = ""

    def start(
        self,
        target_map_xyz: tuple[float, float, float],
        dig_depth_m: float,
        drag_distance_m: float,
        timeout_sec: float,
        snap: RobotSnapshot,
    ) -> Optional[StepOutput]:
        """사전 검증 후 POSITIONING으로 진입. 검증 실패 시 즉시 실패 StepOutput 반환."""
        self.target_map_xyz = target_map_xyz
        self.dig_depth_m = dig_depth_m if dig_depth_m > 0.0 else self.cfg.default_dig_depth_m
        self.drag_distance_m = drag_distance_m if drag_distance_m > 0.0 else self.cfg.default_drag_distance_m
        self.timeout_sec = timeout_sec if timeout_sec > 0.0 else self.cfg.default_timeout_sec

        self.elapsed_sec = 0.0
        self.drag_start_xy = None
        self.drag_start_yaw = None
        self.dragged_distance_m = 0.0
        self.expose_sent = False
        self.stall_accum_sec = 0.0
        self.retract_hold_accum_sec = 0.0
        self.retract_elapsed_sec = 0.0
        self.retract_cmd_sent = False
        self.retract_retry_sent = False
        self._pending_fail_code = ""
        self._pending_fail_msg = ""

        # 1) 리치 검증 (map -> base_link)
        bx, by, bz = map_point_to_base_link(target_map_xyz, snap.x, snap.y, snap.z, snap.yaw_rad)
        self.target_base_xyz = (bx, by, bz)
        if not (self.cfg.reach_min_m <= bx <= self.cfg.reach_max_m) or abs(by) > self.cfg.lateral_max_m:
            self.phase = "IDLE"
            return StepOutput(
                phase="POSITIONING",
                progress=0.0,
                cmd_vel_x=0.0,
                done=True,
                success=False,
                error_code="OUT_OF_REACH",
                message=f"Target out of reach in base_link: x={bx:.2f}m, y={by:.2f}m",
                dragged_distance_m=0.0,
            )

        # 2) 후방 여유 거리 사전 검증
        required_back = self.drag_distance_m + self.cfg.back_clear_margin_m
        if snap.back_clear_dist_m is None:
            if not self.cfg.allow_missing_back_depth:
                self.phase = "IDLE"
                return StepOutput(
                    phase="POSITIONING",
                    progress=0.0,
                    cmd_vel_x=0.0,
                    done=True,
                    success=False,
                    error_code="BACK_BLOCKED",
                    message="Back depth sensor unavailable",
                    dragged_distance_m=0.0,
                )
        elif snap.back_clear_dist_m < required_back:
            self.phase = "IDLE"
            return StepOutput(
                phase="POSITIONING",
                progress=0.0,
                cmd_vel_x=0.0,
                done=True,
                success=False,
                error_code="BACK_BLOCKED",
                message=f"Back clearance too small: {snap.back_clear_dist_m:.2f}m < {required_back:.2f}m",
                dragged_distance_m=0.0,
            )

        self.dig_elapsed_sec = 0.0
        self.phase = "POSITIONING"
        return None

    def _enter_retracting(self, fail_code: str = "", fail_msg: str = "") -> None:
        self.phase = "RETRACTING"
        self.retract_hold_accum_sec = 0.0
        self.retract_elapsed_sec = 0.0
        self.retract_cmd_sent = False
        self.retract_retry_sent = False
        if fail_code and not self._pending_fail_code:
            self._pending_fail_code = fail_code
            self._pending_fail_msg = fail_msg

    def step(self, dt: float, snap: RobotSnapshot, cancel_requested: bool = False) -> StepOutput:
        """매 제어 주기 호출. 다음 명령과 완료 상태를 반환."""
        self.elapsed_sec += dt

        # 공통 안전 감시 (POSITIONING / DIGGING 중)
        if self.phase in ("POSITIONING", "DIGGING"):
            if cancel_requested:
                self._enter_retracting("CANCELED", "Excavation canceled by client")
            elif self.elapsed_sec > self.timeout_sec:
                self._enter_retracting("TIMEOUT", f"Excavation timeout ({self.timeout_sec:.1f}s)")
            elif max(abs(snap.roll_deg), abs(snap.pitch_deg)) > self.cfg.max_tilt_deg:
                self._enter_retracting(
                    "TIP_RISK",
                    f"Tilt limit exceeded: roll={snap.roll_deg:.1f}deg, pitch={snap.pitch_deg:.1f}deg",
                )

        # ── PHASE 1: POSITIONING ──
        if self.phase == "POSITIONING":
            if snap.arm_state == "OBSTRUCTED":
                self._enter_retracting("OBSTRUCTION", "OBSTRUCTION: Arm obstructed during positioning")
            elif snap.arm_state == "PLANTED":
                self.phase = "DIGGING"
                self.drag_start_xy = (snap.x, snap.y)
                self.drag_start_yaw = snap.yaw_rad
                self.stall_accum_sec = 0.0
                return StepOutput(
                    phase="DIGGING",
                    progress=0.30,
                    cmd_vel_x=-abs(self.cfg.drag_speed_mps),
                    cmd_vel_wz=0.0,
                    arm_cmd="HOLD",
                    dragged_distance_m=0.0,
                )
            else:
                prog = min(0.28, 0.30 * (self.elapsed_sec / max(2.5, self.timeout_sec * 0.25)))
                return StepOutput(
                    phase="POSITIONING",
                    progress=prog,
                    cmd_vel_x=0.0,
                    arm_cmd="POSITION",
                    dragged_distance_m=0.0,
                )

        # ── PHASE 2: DIGGING ──
        if self.phase == "DIGGING":
            assert self.drag_start_xy is not None
            self.dig_elapsed_sec += dt
            d = math.hypot(snap.x - self.drag_start_xy[0], snap.y - self.drag_start_xy[1])
            self.dragged_distance_m = d

            # 2-1) 후방 장애물 감시
            if snap.back_clear_dist_m is not None and snap.back_clear_dist_m < self.cfg.back_stop_dist_m:
                self._enter_retracting(
                    "BACK_BLOCKED",
                    f"Back obstacle during digging: {snap.back_clear_dist_m:.2f}m < {self.cfg.back_stop_dist_m:.2f}m",
                )
            # 2-2) 고정 장애물 감시 (팔 관절 추종 오차 또는 후진 정체)
            elif snap.arm_state == "OBSTRUCTED" or snap.arm_max_error_rad > self.cfg.arm_error_rad_limit:
                self._enter_retracting(
                    "OBSTRUCTION",
                    f"OBSTRUCTION: Arm tracking error {snap.arm_max_error_rad:.3f}rad exceeded limit",
                )
            else:
                # 후진 속도 정체 누적
                if abs(snap.lin_vel_x) < self.cfg.stall_speed_mps:
                    self.stall_accum_sec += dt
                else:
                    self.stall_accum_sec = 0.0

                if self.stall_accum_sec >= self.cfg.stall_duration_sec:
                    self._enter_retracting(
                        "OBSTRUCTION",
                        f"OBSTRUCTION: Robot stalled for {self.stall_accum_sec:.2f}s during backward drag",
                    )
                elif d >= self.drag_distance_m:
                    self._enter_retracting()
                else:
                    trigger_expose = False
                    if not self.expose_sent and d >= self.cfg.expose_trigger_dist_m:
                        self.expose_sent = True
                        trigger_expose = True
                    prog = 0.30 + 0.55 * min(1.0, d / max(1e-3, self.drag_distance_m))
                    wz = 0.0
                    if self.drag_start_yaw is not None and self.cfg.heading_hold_kp > 0.0:
                        yaw_err = math.atan2(
                            math.sin(self.drag_start_yaw - snap.yaw_rad),
                            math.cos(self.drag_start_yaw - snap.yaw_rad),
                        )
                        wz = max(
                            -self.cfg.heading_hold_max_wz,
                            min(self.cfg.heading_hold_max_wz, self.cfg.heading_hold_kp * yaw_err),
                        )
                    ramp = (
                        min(1.0, max(0.25, self.dig_elapsed_sec / self.cfg.drag_ramp_sec))
                        if self.cfg.drag_ramp_sec > 0.0
                        else 1.0
                    )
                    return StepOutput(
                        phase="DIGGING",
                        progress=prog,
                        cmd_vel_x=-abs(self.cfg.drag_speed_mps) * ramp,
                        cmd_vel_wz=wz,
                        arm_cmd="HOLD",
                        trigger_expose=trigger_expose,
                        dragged_distance_m=d,
                    )

        # ── PHASE 3: RETRACTING ──
        if self.phase == "RETRACTING":
            self.retract_elapsed_sec += dt
            self.retract_hold_accum_sec += dt

            # 본체 완전 정지(0.3s) 확인 후 팔 복귀 명령 발행
            arm_cmd = None
            retract_retry = False
            if self.retract_hold_accum_sec >= self.cfg.retract_stop_hold_sec:
                arm_cmd = "RETRACT"
                self.retract_cmd_sent = True
                if (
                    not self.retract_retry_sent
                    and snap.arm_state != "STOWED"
                    and self.retract_elapsed_sec >= self.cfg.retract_timeout_sec * 0.5
                ):
                    self.retract_retry_sent = True
                    retract_retry = True

            if self.retract_cmd_sent and snap.arm_state == "STOWED":
                self.phase = "IDLE"
                ok = self._pending_fail_code == ""
                msg = (
                    f"Excavation completed (dragged {self.dragged_distance_m:.2f}m)"
                    if ok
                    else self._pending_fail_msg
                )
                return StepOutput(
                    phase="RETRACTING",
                    progress=1.0,
                    cmd_vel_x=0.0,
                    arm_cmd="RETRACT",
                    done=True,
                    success=ok,
                    error_code=self._pending_fail_code,
                    message=msg,
                    dragged_distance_m=self.dragged_distance_m,
                )

            if self.retract_elapsed_sec >= self.cfg.retract_timeout_sec:
                self.phase = "IDLE"
                retract_msg = (
                    f"RETRACT_TIMEOUT: Arm did not confirm STOWED within "
                    f"{self.cfg.retract_timeout_sec:.1f}s (state={snap.arm_state})"
                )
                err_code = self._pending_fail_code or "TIMEOUT"
                msg = (
                    f"{self._pending_fail_msg}; {retract_msg}"
                    if self._pending_fail_msg
                    else retract_msg
                )
                return StepOutput(
                    phase="RETRACTING",
                    progress=1.0,
                    cmd_vel_x=0.0,
                    arm_cmd="RETRACT",
                    done=True,
                    success=False,
                    error_code=err_code,
                    message=msg,
                    dragged_distance_m=self.dragged_distance_m,
                )

            prog = 0.85 + 0.14 * min(1.0, self.retract_elapsed_sec / max(1.0, self.cfg.retract_timeout_sec * 0.5))
            return StepOutput(
                phase="RETRACTING",
                progress=prog,
                cmd_vel_x=0.0,
                arm_cmd=arm_cmd,
                retract_retry=retract_retry,
                dragged_distance_m=self.dragged_distance_m,
            )

        return StepOutput(phase="IDLE", progress=0.0, cmd_vel_x=0.0, done=True, success=False, error_code="UNKNOWN")
