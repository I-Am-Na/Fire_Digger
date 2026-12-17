"""열원의 map 좌표 (x, y, z)를 받아 다가가 굴착하고, 굴착이 끝난 자리·팔 자세에서 바로 물을 분사한다.
순서: APPROACH → DIG(접지·후진 견인) → LIFT(갈퀴를 든 자세에서 조준) → SPRAY(매 프레임 재조준) → STOW → DONE.
연동: spot_arm_excavate_bridge.py의 local_demo 연결부(step·reset), ember_mission의 ExcavationFSM과 yaml 설정, water_spray.py.
ROS 토픽 없음. 장애물은 피하지 않고, 열원의 온도·라벨도 바꾸지 않는다. 시험: ../test_spray_terrain.py
"""
import json
import math
from dataclasses import fields
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np

MISSION = Path(__file__).resolve().parents[2] / "ros2_ws/src/ember_mission"
POS_TOL_M, YAW_TOL_RAD = 0.10, 0.08
MIN_SPEED_MPS = 0.20               # 이보다 느린 명령에는 보행 정책이 제자리에 서 있다
SETTLE_S = 0.3                     # 정렬 상태를 이 시간 유지하면 멈춘 것으로 본다
APPROACH_TIMEOUT_S = 40.0
AIM_RATE_RAD_S = 2.0               # 조준하고 몸 흔들림을 따라가는 팔 속도
AIM_TOL_M = 0.05                   # 물줄기와 열원 중심의 거리가 이보다 작아야 분사를 시작한다
LIFT_TIMEOUT_S = 8.0
SPRAY_S = 6.0


def _ros_params(name):
    import yaml
    return next(iter(yaml.safe_load((MISSION / "config" / name).read_text()).values()))["ros__parameters"]


class SprayDemo:
    """브리지가 프레임마다 step()을 부른다. target은 map 좌표 (x, y, z), 단위 m."""

    def __init__(self, target):
        self.target = np.asarray(target, float)
        if self.target.shape != (3,) or not np.isfinite(self.target).all():
            raise ValueError(f"열원 좌표는 유한한 (x, y, z)여야 합니다: {target}")
        core = runpy.run_path(str(MISSION / "ember_mission/excavation_core.py"))
        params, mission = _ros_params("excavate_ember.yaml"), _ros_params("mission_manager.yaml")
        names = {f.name for f in fields(core["ExcavationConfig"])}
        self.snapshot = core["RobotSnapshot"]
        self.fsm = core["ExcavationFSM"](core["ExcavationConfig"](**{k: v for k, v in params.items() if k in names}))
        self.standoff = mission["approach_standoff_m"]
        self.depth = mission["shallow_dig_depth_m"]
        self.aim = self.spray = None
        self.reset()

    def connect(self, stage, bridge, body_path, aim, spray):
        """bridge.setup() 뒤, Play 전에 한 번 호출한다."""
        self.aim = aim.from_stage(stage, body_path, bridge.joint_ops)
        self.spray = spray(stage)

    def reset(self):
        """Timeline Stop에서 호출된다. 다시 Play하면 처음부터 시작한다."""
        self.phase, self.phase_s, self.aligned_s = "READY", 0.0, 0.0
        self.success, self.last_command = None, None
        self.misses = []
        if self.spray is not None:
            self.spray.clear()

    def _go(self, phase, note=""):
        self.phase, self.phase_s = phase, 0.0
        print(f"[spray] {phase}{' · ' + note if note else ''}", flush=True)

    def _finish(self, bridge, ok, note):
        """분사를 멈추고 팔을 접는다."""
        self.success = ok
        self.spray.stop()
        if bridge.arm_state != "STOWED":
            self._command(bridge, "RETRACT")
        self._go("STOW", note)

    def _command(self, bridge, cmd):
        payload = {"cmd": cmd}
        if cmd == "POSITION":
            payload.update(target_base_xyz=self.fsm.target_base_xyz, dig_depth_m=self.depth)
        bridge._on_arm_cmd(SimpleNamespace(data=json.dumps(payload)))
        self.last_command = cmd

    def _snapshot(self, bridge, pos, rot):
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        vx, vy, _ = bridge.spot.robot.get_linear_velocity()
        return self.snapshot(
            x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
            roll_deg=math.degrees(math.atan2(rot[2, 1], rot[2, 2])),
            pitch_deg=math.degrees(math.asin(float(np.clip(-rot[2, 0], -1, 1)))), yaw_rad=yaw,
            lin_vel_x=float(vx) * math.cos(yaw) + float(vy) * math.sin(yaw),
            back_clear_dist_m=None, arm_state=bridge.arm_state)

    def step(self, bridge, dt):
        bridge.cmd_vel.fill(0)
        if self.phase == "DONE":
            return
        self.phase_s += dt
        pos, rot, _ = bridge._arm_pose()
        if self.phase == "READY" and self.phase_s >= 1.0:
            self._go("APPROACH", "열원 ({:.2f}, {:.2f}, {:.2f})".format(*self.target))
        elif self.phase == "APPROACH":
            self._approach(bridge, dt, pos, rot)
        elif self.phase == "DIG":
            self._dig(bridge, dt, pos, rot)
        elif self.phase in ("LIFT", "SPRAY"):
            self._aim_and_spray(bridge, dt, pos, rot)
        elif self.phase == "STOW" and bridge.arm_state == "STOWED" and self.spray.target is None:
            self._go("DONE", "성공" if self.success else "실패")

        # 물줄기는 노즐이 실제로 향한 방향으로 나간다.
        tip, direction = self.aim.tip(bridge.arm_cur)
        self.spray.update(dt, pos + rot @ tip, rot @ direction)

    def _approach(self, bridge, dt, pos, rot):
        dx, dy = self.target[:2] - pos[:2]
        distance = math.hypot(dx, dy)
        error = math.atan2(dy, dx) - math.atan2(rot[1, 0], rot[0, 0])
        error = math.atan2(math.sin(error), math.cos(error))
        snap = self._snapshot(bridge, pos, rot)
        tilt = max(abs(snap.roll_deg), abs(snap.pitch_deg))
        if self.phase_s > APPROACH_TIMEOUT_S or tilt > self.fsm.cfg.max_tilt_deg:
            self._finish(bridge, False, f"접근 중단 · 열원까지 {distance:.2f} m · 기울기 {tilt:.1f}°")
            return
        if abs(distance - self.standoff) > POS_TOL_M or abs(error) > YAW_TOL_RAD:
            self.aligned_s = 0.0
            if abs(error) < 0.35:
                ahead = distance - self.standoff
                if abs(ahead) > 0.5 * POS_TOL_M:
                    bridge.cmd_vel[0] = math.copysign(np.clip(1.5 * abs(ahead), MIN_SPEED_MPS, 0.45), ahead)
            bridge.cmd_vel[2] = np.clip(1.8 * error, -0.5, 0.5)
            return
        self.aligned_s += dt
        if self.aligned_s < SETTLE_S:
            return
        failure = self.fsm.start(tuple(self.target), self.depth, 0.0, 0.0, snap)   # 0 = yaml 기본값
        if failure:
            self._finish(bridge, False, f"굴착 시작 실패 · {failure.message}")
        else:
            self._go("DIG", f"열원까지 {distance:.2f} m")

    def _dig(self, bridge, dt, pos, rot):
        out = self.fsm.step(dt, self._snapshot(bridge, pos, rot))
        if out.arm_cmd == "RETRACT" or out.done:
            if self.fsm._pending_fail_code or out.arm_cmd != "RETRACT":
                self._finish(bridge, False, f"굴착 실패 · {self.fsm._pending_fail_msg or out.message}")
                return
            # 갈퀴를 들어 올리는 동작까지만 하고, 팔을 접는 동작은 분사 뒤로 미룬다.
            self._command(bridge, "RETRACT")
            del bridge.phase_waypoints[1:]
            bridge.target_final_state = "RETRACTING"
            self._go("LIFT", f"견인 {out.dragged_distance_m:.2f} m · 열원까지 {math.dist(pos[:2], self.target[:2]):.2f} m")
            return
        if out.arm_cmd and out.arm_cmd != self.last_command:
            self._command(bridge, out.arm_cmd)
        bridge.cmd_vel[:] = (out.cmd_vel_x, 0.0, out.cmd_vel_wz)

    def _aim_and_spray(self, bridge, dt, pos, rot):
        if bridge.phase_waypoints:         # 갈퀴를 아직 들어 올리는 중
            return
        local = rot.T @ (self.target - pos)
        goal = np.array(bridge.arm_cur, float)
        goal[:6], best = self.aim.solve(goal, local)
        step = AIM_RATE_RAD_S * dt
        bridge.arm_cur = (bridge.arm_cur + np.clip(goal - bridge.arm_cur, -step, step)).astype(np.float32)
        bridge._apply_arm_angles()
        miss = self.aim.miss(bridge.arm_cur, local)
        if self.phase == "LIFT":
            if miss < AIM_TOL_M and np.max(np.abs(goal - bridge.arm_cur)) < 0.03:
                tip, direction = self.aim.tip(bridge.arm_cur)
                down = -math.degrees(math.asin((rot @ direction)[2]))
                self.spray.start(self.target)
                self._go("SPRAY", f"노즐~열원 {np.linalg.norm(local - tip) * 100:.0f} cm · 아래로 {down:.0f}° · "
                                  f"손목 {math.degrees(goal[4]):.0f}°")
            elif self.phase_s > LIFT_TIMEOUT_S:
                self._finish(bridge, False, f"조준 실패 · 최소 오차 {best * 100:.0f} cm")
            return
        self.misses.append(miss)
        if self.phase_s >= SPRAY_S:
            worst = max(self.misses)
            self._finish(bridge, worst < AIM_TOL_M, f"분사 {SPRAY_S:.0f}초 · 조준 오차 평균 "
                         f"{np.mean(self.misses) * 100:.1f} cm, 최대 {worst * 100:.1f} cm")
