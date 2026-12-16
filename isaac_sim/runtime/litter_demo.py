"""PC A 단독 시연에서 지정한 매립 잔불에 접근하고 50cm 견인 후 팔을 회수한다.
ember_mission의 ExcavationFSM을 직접 호출해 Spot 굴착 브리지에 명령한다.
시뮬레이션 시간과 실제 몸체 자세를 사용하며 낙엽 노출은 갈퀴 궤적으로만 판정한다.
"""
import json
import math
from pathlib import Path
import runpy
from types import SimpleNamespace


class LitterDemo:
    def __init__(self, target):
        root = Path(__file__).resolve().parents[2]
        core = runpy.run_path(str(root / "ros2_ws/src/ember_mission/ember_mission/excavation_core.py"))
        self.snapshot = core["RobotSnapshot"]
        self.fsm = core["ExcavationFSM"](core["ExcavationConfig"]())
        self.target = (target["x"], target["y"], target["z"])
        self.name = target["id"]
        self.reset()

    def reset(self):
        self.phase = "READY"
        self.elapsed = 0.
        self.aligned = 0.
        self.last_command = None

    def _phase(self, phase):
        if self.phase != phase:
            self.phase = phase
            print(f"[litter-demo] {self.name} · {phase}", flush=True)

    def _pose(self, bridge):
        pos, quat = bridge.spot.robot.get_world_pose()
        w, x, y, z = map(float, quat)
        roll = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
        pitch = math.asin(max(-1., min(1., 2*(w*y - z*x))))
        yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        vx, vy, _ = bridge.spot.robot.get_linear_velocity()
        return self.snapshot(
            x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
            roll_deg=math.degrees(roll), pitch_deg=math.degrees(pitch), yaw_rad=yaw,
            lin_vel_x=float(vx)*math.cos(yaw) + float(vy)*math.sin(yaw),
            back_clear_dist_m=None, arm_state=bridge.arm_state,
        )

    def step(self, bridge, dt):
        bridge.cmd_vel.fill(0)
        if self.phase == "DONE":
            return
        self.elapsed += dt
        if self.elapsed < 1.:
            return
        snap = self._pose(bridge)
        if self.phase in ("READY", "APPROACH"):
            self._phase("APPROACH")
            dx, dy = self.target[0] - snap.x, self.target[1] - snap.y
            distance = math.hypot(dx, dy)
            heading = math.atan2(dy, dx) - snap.yaw_rad
            error = math.atan2(math.sin(heading), math.cos(heading))
            tilt = max(abs(snap.roll_deg), abs(snap.pitch_deg))
            if self.elapsed > 25. or tilt > self.fsm.cfg.max_tilt_deg:
                print(f"[litter-demo] 접근 중단 · 거리 {distance:.2f} m · 기울기 {tilt:.1f}°")
                self._phase("DONE")
                return
            if abs(distance - .80) > .045 or abs(error) > .06:
                self.aligned = 0.
                if abs(error) < .35:
                    bridge.cmd_vel[0] = max(-.15, min(.45, 1.5 * (distance - .80)))
                bridge.cmd_vel[2] = max(-.5, min(.5, 1.8 * error))
                return
            self.aligned += dt
            if self.aligned < .25:
                return
            failure = self.fsm.start(self.target, dig_depth_m=.05, drag_distance_m=.50,
                                     timeout_sec=18., snap=snap)
            if failure:
                print(f"[litter-demo] 굴착 시작 실패 · {failure.message}")
                self._phase("DONE")
                return

        out = self.fsm.step(dt, snap)
        self._phase(out.phase)
        if out.done:
            pile = next(p for p in bridge.litter_rake.piles if p.ember.GetName() == self.name)
            print(f"[litter-demo] 견인 {out.dragged_distance_m:.2f} m · 팔 {bridge.arm_state} · "
                  f"잔불 노출={pile.exposed} · {out.message}", flush=True)
            self._phase("DONE")
            return
        if out.arm_cmd and out.arm_cmd != self.last_command:
            payload = {"cmd": out.arm_cmd}
            if out.arm_cmd == "POSITION":
                payload.update(target_base_xyz=self.fsm.target_base_xyz, dig_depth_m=.05)
            bridge._on_arm_cmd(SimpleNamespace(data=json.dumps(payload)))
            self.last_command = out.arm_cmd
        bridge.cmd_vel[:] = (out.cmd_vel_x, 0., out.cmd_vel_wz)
