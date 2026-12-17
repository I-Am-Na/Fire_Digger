"""/spray/command로 받은 map 좌표를 조준해 분사하고 /spray/status 내용을 만드는 팔 분사 상태 기계.
순서: AIMING → SPRAYING → STOWING → DONE | FAILED. 물이 실제로 닿은 곳이 잔불 원판 안이면 잔불과 연기를 끈다(EmberField).
Isaac 모듈은 EmberField 안에서만 import하므로 상태 기계는 pytest로 시험할 수 있다.
연동: spot_arm_excavate_bridge.py(팔·자세·토픽), water_spray.py(NozzleAim·WaterSpray), docs/INTERFACE_SPEC.md 2.8절.
"""
import math

import numpy as np

# 분사 자세 (deg). sh0·wr0는 열원에 맞춰 자동 계산한다.
READY_DEG = {"sh0": 0.0, "sh1": -140.0, "el0": 150.0, "el1": 0.0, "wr0": 0.0, "wr1": 0.0, "f1x": 0.0}
AIM_RATE_RAD_S = 2.0
AIM_TOL_M = 0.05                   # 물줄기와 열원 중심의 거리가 이 안이어야 명중
AIM_TIMEOUT_S = 8.0
MAX_RANGE_M = 2.5                  # 몸통에서 열원까지의 수평 거리 상한
DEFAULT_DURATION_S, MAX_DURATION_S = 6.0, 30.0
STATUS_PERIOD_S = 0.5
MIN_HIT_S = 1.0                    # 원판 안에 물이 이 시간 이상 떨어져야 꺼진다
EMBERS_PATH, SMOKE_PATH = "/World/PostFireWorld/Embers", "/World/PostFireSmoke"


def impact_xy(origin, direction, height):
    """노즐 끝에서 나간 물줄기가 높이 height 평면에 닿는 (x, y). 위로 쏘면 None."""
    if direction[2] > -1e-6 or origin[2] <= height:
        return None
    t = (height - origin[2]) / direction[2]
    return origin[0] + t * direction[0], origin[1] + t * direction[1]


class EmberField:
    """장면의 잔불 원판 위치·크기를 읽고, 물을 맞은 잔불의 표시와 연기를 끈다. 변경은 세션 레이어에만 쓴다."""

    def __init__(self, stage):
        self.stage, self.off = stage, []

    def embers(self):
        """[(이름, 원판 중심 World xyz, 반경 m)]"""
        from pxr import Usd, UsdGeom
        root = self.stage.GetPrimAtPath(EMBERS_PATH)
        if not root:
            return []
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
        found = []
        for prim in root.GetAllChildren():
            if prim.GetName().endswith("_Exposed"):      # 같은 잔불의 노출용 사본
                continue
            disc = prim.GetChild("Disc")
            if disc:
                # 꺼서 숨긴 원판도 크기를 잴 수 있게 로컬 extent와 변환을 직접 쓴다.
                box = cache.ComputeUntransformedBound(disc)
                box.Transform(UsdGeom.XformCache().GetLocalToWorldTransform(disc))
                size = box.ComputeAlignedRange().GetSize()
                center = box.ComputeCentroid()
                found.append((prim.GetName(), tuple(float(v) for v in center), max(size[0], size[1]) / 2))
        return found

    def _set(self, name, on):
        from pxr import Usd, UsdGeom
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            # 굴착으로 드러난 잔불은 원래 프림이 아니라 <이름>_Exposed 프림이 화면에 보인다 (runtime/litter_rake.py).
            for path in (f"{EMBERS_PATH}/{name}", f"{EMBERS_PATH}/{name}_Exposed"):
                prim = self.stage.GetPrimAtPath(path)
                if not prim:
                    continue
                image = UsdGeom.Imageable(prim)
                if on:      # 덮어쓴 값만 지워 litter_rake 가 정한 표시 상태로 돌린다
                    image.GetVisibilityAttr().Clear()
                else:
                    image.MakeInvisible()
            smoke = self.stage.GetPrimAtPath(f"{SMOKE_PATH}/{name}")
            for prim in Usd.PrimRange(smoke) if smoke else ():
                if prim.GetTypeName() == "FlowEmitterSphere":
                    attr = prim.GetAttribute("enabled")
                    attr.Clear() if on else attr.Set(False)

    def extinguish(self, name):
        if name not in self.off:
            self._set(name, False)
            self.off.append(name)

    def restore(self):
        for name in self.off:
            self._set(name, True)
        self.off = []


class SprayController:
    """브리지가 명령은 on_command(), 매 프레임은 step()으로 넘긴다. publish(dict)는 상태를 내보낸다."""

    def __init__(self, aim, spray, stow_rad, ready_rad, publish, field=None):
        self.aim, self.spray, self.publish, self.field = aim, spray, publish, field
        self.stow = np.asarray(stow_rad, np.float32)
        self.ready = np.asarray(ready_rad, np.float32)
        self.reset()

    def reset(self):
        """Timeline Stop에서 호출한다. 진행 중인 분사를 버린다."""
        self.state, self.request_id, self.target = "IDLE", None, None
        self.message, self.miss_m = "", None
        self.duration_s, self.phase_s, self.status_s = DEFAULT_DURATION_S, 0.0, 0.0
        self.failure = ""
        self.embers, self.hit_s, self.extinguished, self.nearest_m = [], {}, [], None
        if self.spray is not None:
            self.spray.clear()
        if self.field is not None:
            self.field.restore()

    @property
    def active(self):
        """팔을 이 상태 기계가 쓰고 있는지. True면 주행·굴착 명령을 막는다."""
        return self.state in ("AIMING", "SPRAYING", "STOWING")

    def _go(self, state, message=""):
        self.state, self.phase_s, self.message = state, 0.0, message
        self._send()

    def _send(self):
        self.status_s = 0.0
        self.publish({
            "request_id": self.request_id,
            "state": self.state,
            "target_map_xyz": None if self.target is None else [round(float(v), 3) for v in self.target],
            "miss_m": None if self.miss_m is None else round(float(self.miss_m), 3),
            "message": self.message,
            # 장면에 잔불이 없으면 판정할 수 없어 필드를 넣지 않는다.
            **({"extinguished": self.extinguished} if self.embers else {}),
        })

    def on_command(self, data, arm_state):
        """{"cmd": "START"|"STOP", "request_id", "target_map_xyz", "duration_s"}를 처리한다."""
        cmd = str(data.get("cmd", "")).upper()
        request_id = str(data.get("request_id") or "")
        if cmd == "STOP":
            if self.state in ("AIMING", "SPRAYING"):
                self._stow("CANCELED: STOP 명령")
            return
        if cmd != "START" or not request_id or request_id == self.request_id:
            return
        if self.active:
            self.publish({"request_id": request_id, "state": "FAILED", "target_map_xyz": None,
                          "miss_m": None, "message": "BUSY: 다른 분사를 진행 중입니다"})
            return
        self.request_id, self.miss_m, self.failure = request_id, None, ""
        self.embers = self.field.embers() if self.field is not None else []
        self.hit_s, self.extinguished, self.nearest_m = {}, [], None
        try:
            target = np.asarray(data.get("target_map_xyz"), float)
            duration = float(data.get("duration_s") or DEFAULT_DURATION_S)
        except (TypeError, ValueError):
            target, duration = None, DEFAULT_DURATION_S
        if target is None or target.shape != (3,) or not np.isfinite(target).all():
            self.target = None
            self._go("FAILED", "BAD_TARGET: target_map_xyz는 유한한 [x, y, z]여야 합니다")
            return
        self.target = target
        self.duration_s = min(MAX_DURATION_S, max(1.0, duration if math.isfinite(duration) else DEFAULT_DURATION_S))
        if self.aim is None or self.spray is None:
            self._go("FAILED", "UNAVAILABLE: 소화 킷 또는 Flow를 준비하지 못했습니다")
        elif arm_state != "STOWED":
            self._go("FAILED", f"ARM_BUSY: 팔 상태 {arm_state}")
        else:
            self._go("AIMING")

    def _stow(self, failure=""):
        self.failure = failure
        self.spray.stop()
        self._go("STOWING", failure)

    def _move(self, bridge, goal, dt):
        step = AIM_RATE_RAD_S * dt
        bridge.arm_cur = (bridge.arm_cur + np.clip(goal - bridge.arm_cur, -step, step)).astype(np.float32)
        bridge._apply_arm_angles()

    def step(self, bridge, dt):
        if self.request_id is None or self.spray is None:
            return
        self.phase_s += dt
        self.status_s += dt
        if self.active:
            pos, rot, _ = bridge._arm_pose()
            if self.state == "STOWING":
                self._move(bridge, self.stow, dt)
                if np.max(np.abs(self.stow - bridge.arm_cur)) < 0.02 and self.spray.target is None:
                    self._go("FAILED" if self.failure else "DONE", self.failure or "분사 완료")
            else:
                self._aim_and_spray(bridge, dt, pos, rot)
            if self.aim is not None:
                # 물줄기는 노즐이 실제로 향한 방향으로 나간다.
                tip, direction = self.aim.tip(bridge.arm_cur)
                self.spray.update(dt, pos + rot @ tip, rot @ direction)
                if self.state == "SPRAYING":
                    self._judge_hit(dt, pos + rot @ tip, rot @ direction)
        if self.status_s >= STATUS_PERIOD_S:
            self._send()                  # 종료 상태도 반복해 보내 늦게 붙은 구독자가 놓치지 않게 한다

    def _judge_hit(self, dt, origin, direction):
        """실제 착탄 지점이 원판 안이면 시간을 쌓고, 충분하면 그 잔불을 끈다."""
        for name, center, radius in self.embers:
            point = impact_xy(origin, direction, center[2])
            if point is None:
                continue
            gap = math.hypot(point[0] - center[0], point[1] - center[1])
            self.nearest_m = gap if self.nearest_m is None else min(self.nearest_m, gap)
            if gap > radius:
                continue
            self.hit_s[name] = self.hit_s.get(name, 0.0) + dt
            position = [round(v, 3) for v in center]
            if self.hit_s[name] >= MIN_HIT_S and position not in self.extinguished:
                self.field.extinguish(name)
                self.extinguished.append(position)
                self._send()

    def _result(self):
        """분사를 마친 뒤의 실패 사유. 성공이면 빈 문자열."""
        if self.embers:            # 조준 오차가 아니라 물이 실제로 닿은 곳으로 판정한다
            if self.extinguished:
                return ""
            gap = "" if self.nearest_m is None else f" (가장 가까운 원판 중심에서 {self.nearest_m * 100:.0f} cm)"
            return f"MISSED: 물이 열원 안에 닿지 않았습니다{gap}"
        return "" if self.worst_miss < AIM_TOL_M else f"AIM_FAILED: 분사 중 최대 오차 {self.worst_miss * 100:.0f} cm"

    def _aim_and_spray(self, bridge, dt, pos, rot):
        local = rot.T @ (self.target - pos)
        if self.state == "AIMING" and math.hypot(local[0], local[1]) > MAX_RANGE_M:
            self._stow(f"OUT_OF_RANGE: 열원까지 {math.hypot(local[0], local[1]):.2f} m")
            return
        goal = np.array(self.ready, float)
        goal[:6], _ = self.aim.solve(goal, local)
        self._move(bridge, goal, dt)
        self.miss_m = self.aim.miss(bridge.arm_cur, local)
        if self.state == "AIMING":
            if self.miss_m < AIM_TOL_M and np.max(np.abs(goal - bridge.arm_cur)) < 0.03:
                self.spray.start(self.target)
                self.worst_miss = self.miss_m
                self._go("SPRAYING")
            elif self.phase_s > AIM_TIMEOUT_S:
                self._stow(f"AIM_FAILED: 조준 오차 {self.miss_m * 100:.0f} cm")
            return
        self.worst_miss = max(self.worst_miss, self.miss_m)
        if self.phase_s >= self.duration_s:
            self.miss_m = self.worst_miss
            self._stow(self._result())
