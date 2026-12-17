"""노즐 끝에서 열원까지 물줄기처럼 보이는 길고 얇은 Flow 연기를 만든다. 시각 효과만 있고 물리·온도는 바꾸지 않는다.
NozzleAim은 열원 좌표로 어깨 요(sh0)·손목 피치(wr0)를 계산하고, WaterSpray는 노즐에서 열원까지 직선으로 방출구를 늘어놓는다.
연동: rl/.assets/suppression 소화 킷의 spray_tip(+X 분사 방향), omni.flowusd Fire 프리셋. ROS 토픽 없음.
사용: runtime/spray_demo.py(지형에서 접근·분사), test_water_spray.py(단위 시험)
"""
import glob
import math
import os

import numpy as np

SPRAY_PATH = "/World/WaterSpray"
FLOW_LAYER = 9                     # create_flow_fire.py 7, create_postfire_world.py 8 과 분리
SPEED_MPS = 5.0                    # 물줄기가 뻗어 나가는 속도
EMITTERS = 100                     # 줄기를 이루는 방출구 수
CELL_M = 0.006                     # Flow 격자 크기. 키우면 가볍지만 줄기가 굵어진다
RADIUS_M = (0.007, 0.011)          # 줄기 반경 (노즐 쪽, 열원 쪽)
SMOKE = 1.0                        # 방출 농도
FADE = 5.0                         # 줄기 밖으로 새어 나온 연기가 사라지는 속도
ATTENUATION = 60.0                 # 불투명도 (1/m, 클수록 진함). 줄기가 2 cm 정도로 얇아 큰 값이 필요하다
COLOR = (0.62, 0.82, 1.0)          # 물빛 (옅은 하늘색)
BRIGHTNESS = 6.0                   # 색 밝기. 어두운 바닥 앞에서도 보이게 1보다 크게 둔다
SPLASH_RADIUS_M = 0.022            # 열원에 부딪힌 자리의 물보라


def line_miss(origin, direction, target):
    """노즐 방향 직선이 target에 가장 가까워지는 지점까지의 (길이, 그때의 거리) m."""
    to = np.asarray(target, float) - origin
    length = max(0.0, float(np.dot(to, direction)))
    return length, float(np.linalg.norm(to - length * np.asarray(direction)))


# ───────── 조준 ─────────
def _axis_rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array({"X": [[1, 0, 0], [0, c, -s], [0, s, c]],
                     "Y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "Z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], float)


class NozzleAim:
    """몸통(base_link) 기준 노즐 위치·방향과, 노즐이 열원을 향하는 sh0·wr0를 계산한다. 각도는 rad."""
    KEYS = ("sh0", "sh1", "el0", "el1", "wr0", "wr1")

    def __init__(self, offsets, axes, tip_offset, tip_direction):
        self.offsets = [np.asarray(v, float) for v in offsets]
        self.axes = list(axes)
        self.tip_offset = np.asarray(tip_offset, float)
        self.tip_direction = np.asarray(tip_direction, float)

    @classmethod
    def from_stage(cls, stage, body_path, joint_ops):
        """브리지의 관절(joint_ops)과 소화 킷의 spray_tip 프림에서 치수를 읽는다."""
        from pxr import Gf, Usd, UsdGeom
        tip = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(body_path)) if p.GetName() == "spray_tip"), None)
        if tip is None:
            raise RuntimeError("소화 킷의 spray_tip이 없습니다 (rl/.assets/suppression 확인)")
        links = [joint_ops[k][0].GetAttr().GetPrim() for k in cls.KEYS]
        offsets = [p.GetAttribute("xformOp:translate").Get() for p in links]
        m = UsdGeom.XformCache().ComputeRelativeTransform(tip, links[-1])[0]
        d = np.array(m.TransformDir(Gf.Vec3d(1, 0, 0)))
        return cls(offsets, [joint_ops[k][1] for k in cls.KEYS], m.ExtractTranslation(), d / np.linalg.norm(d))

    def tip(self, angles):
        """angles(sh0~wr1)에서 노즐 끝 위치와 분사 방향 (base_link)."""
        p, rot = np.zeros(3), np.eye(3)
        for offset, axis, angle in zip(self.offsets, self.axes, angles):
            p = p + rot @ offset
            rot = rot @ _axis_rotation(axis, angle)
        return p + rot @ self.tip_offset, rot @ self.tip_direction

    def solve(self, angles, target, limit=(math.radians(60), math.radians(105))):
        """target(base_link)을 향하도록 sh0·wr0만 바꾼 각도와 (빗나간 거리 m)를 반환한다."""
        q, target = np.array(angles[:6], float), np.asarray(target, float)
        shoulder = self.offsets[0]         # 노즐은 어깨 축을 지나는 수직면에 있으므로 방위각은 어깨에서 잰다
        q[0] = np.clip(math.atan2(target[1] - shoulder[1], target[0] - shoulder[0]), -limit[0], limit[0])
        for _ in range(40):
            p, d = self.tip(q)
            to = target - p
            # 팔의 수직면 안에서 잰 각도라 열원이 노즐 바로 아래나 안쪽에 있어도 맞는다.
            plane = np.array([math.cos(q[0]), math.sin(q[0]), 0.0])
            error = math.atan2(d[2], d @ plane) - math.atan2(to[2], to @ plane)
            error = math.atan2(math.sin(error), math.cos(error))
            if abs(error) < 1e-5:
                break
            # 손목을 돌리면 노즐 위치도 움직이므로 절반씩 좁혀 간다. +Y 회전 = 아래로
            q[4] = np.clip(q[4] + 0.5 * error, -limit[1], limit[1])
        return q, self.miss(q, target)

    def miss(self, angles, target):
        """분사 방향 직선과 target(base_link)의 거리 (m)."""
        return line_miss(*self.tip(angles), target)[1]


# ───────── Flow 효과 ─────────
def _enable_flow():
    import carb.settings
    import omni.kit.app
    mgr = omni.kit.app.get_app().get_extension_manager()
    for ext in ("omni.usd.schema.flow", "omni.flowusd"):
        if not mgr.is_extension_enabled(ext):
            mgr.set_extension_enabled_immediate(ext, True)
    for key in ("enabled", "rayTracedTranslucencyEnabled", "rayTracedReflectionsEnabled", "pathTracingEnabled"):
        carb.settings.get_settings().set(f"/rtx/flow/{key}", True)


class WaterSpray:
    """노즐에서 target까지의 물줄기. 길이 단위는 m, 좌표는 World(= map)."""

    def __init__(self, stage, path=SPRAY_PATH):
        self.stage, self.path = stage, path
        self.target, self.radius = None, 0.0
        self.on = False
        self.head = self.tail = 0.0        # 물줄기 앞·뒤 끝이 지난 시간 (s)
        self.duration = 0.0
        self._last = None
        self._enabled = [False] * (EMITTERS + 1)
        self._build()

    def _build(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, Vt
        if abs(UsdGeom.GetStageMetersPerUnit(self.stage) - 1.0) > 1e-6 or \
                UsdGeom.GetStageUpAxis(self.stage) != UsdGeom.Tokens.z:
            raise RuntimeError("m 단위, Z-up 스테이지만 지원합니다.")
        if self.stage.GetPrimAtPath(self.path):
            raise RuntimeError(f"{self.path} 가 이미 있습니다. 지우고 몇 프레임 뒤에 다시 만드세요.")
        _enable_flow()
        hits = sorted(glob.glob(os.path.expanduser(
            "~/isaacsim/extscache/omni.flowusd-*/data/presets/Fire/Fire.usda")))
        if not hits:
            raise FileNotFoundError("Flow Fire.usda 프리셋 없음")
        layer = self.stage.GetEditTarget().GetLayer()
        if not Sdf.CopySpec(Sdf.Layer.FindOrOpen(hits[-1]), "/Fire", layer, self.path):
            raise RuntimeError("Flow 프리셋 복사 실패")

        def put(rel, **attrs):
            prim = self.stage.GetPrimAtPath(f"{self.path}/{rel}")
            for name, value in attrs.items():
                prim.GetAttribute(name).Set(value)

        # 불꽃·부력·소용돌이를 모두 끄고 연기만 남겨 곧은 줄기를 만든다.
        put("flowSimulate", densityCellSize=CELL_M)
        put("flowSimulate/advection", combustionEnabled=False, buoyancyPerTemp=0.0, buoyancyPerSmoke=0.0,
            gravity=Gf.Vec3f(0, 0, 0))
        put("flowSimulate/advection/smoke", fade=FADE, damping=0.3)
        put("flowSimulate/advection/velocity", fade=3.0, damping=0.3)
        put("flowSimulate/vorticity", enabled=False)
        put("flowSimulate/summaryAllocate", speedThreshold=1.0)
        put("flowRender/rayMarch", attenuation=ATTENUATION, shadowFactor=0.0)
        put("flowOffscreen/shadow", enabled=False)     # 자기 그림자가 있으면 물이 검게 보인다
        cmap = self.stage.GetPrimAtPath(f"{self.path}/flowOffscreen/colormap")
        n = len(cmap.GetAttribute("rgbaPoints").Get())
        cmap.GetAttribute("rgbaPoints").Set(Vt.Vec4fArray([Gf.Vec4f(*COLOR, 0.8)] * n))
        cmap.GetAttribute("colorScale").Set(BRIGHTNESS)

        src = f"{self.path}/flowEmitterSphere"
        self.emitters = []
        for i in range(EMITTERS + 1):      # 마지막 하나는 물보라
            dst = f"{self.path}/jet_{i:02d}" if i < EMITTERS else f"{self.path}/splash"
            Sdf.CopySpec(layer, src, layer, dst)
            prim = self.stage.GetPrimAtPath(dst)
            for name, value in dict(
                    enabled=False, fuel=0.0, coupleRateFuel=0.0, burn=0.0, temperature=0.0, coupleRateTemperature=0.0,
                    smoke=SMOKE, coupleRateSmoke=60.0, coupleRateVelocity=60.0, multisample=True,
                    velocityIsWorldSpace=True).items():
                prim.GetAttribute(name).Set(value)
            f = i / (EMITTERS - 1)
            prim.GetAttribute("radius").Set(
                RADIUS_M[0] + (RADIUS_M[1] - RADIUS_M[0]) * f if i < EMITTERS else SPLASH_RADIUS_M)
            self.emitters.append(prim)
        self.emitters[-1].GetAttribute("smoke").Set(SMOKE * 0.35)
        self.stage.RemovePrim(src)
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.path)):
            if prim.GetAttribute("layer"):
                prim.GetAttribute("layer").Set(FLOW_LAYER)

    def start(self, target, radius=0.0):
        """target(열원 중심, World)으로 분사를 시작한다. radius를 주면 물줄기가 열원 표면에서 끝난다."""
        self.target, self.radius = np.asarray(target, float), float(radius)
        self.on, self.head, self.tail, self._last = True, 0.0, 0.0, None

    def stop(self):
        """분사를 멈춘다. 이미 나온 물줄기는 끝까지 날아간 뒤 사라진다."""
        self.on = False

    def clear(self):
        """물줄기를 바로 없앤다 (Timeline Stop용)."""
        for i, prim in enumerate(self.emitters):
            prim.GetAttribute("enabled").Set(False)
            self._enabled[i] = False
        self.target, self.on = None, False

    def _place(self, p, d):
        from pxr import Gf
        key = np.concatenate([p, d, self.target])
        if self._last is not None and np.allclose(key, self._last, atol=2e-3):
            return
        self._last = key
        length, self.miss = line_miss(p, d, self.target)
        length = max(0.0, length - self.radius)
        self.duration = length / SPEED_MPS
        pos, vel = p + d * np.linspace(0, length, EMITTERS)[:, None], SPEED_MPS * d
        for prim, q in zip(self.emitters, pos):
            prim.GetAttribute("position").Set(Gf.Vec3f(*map(float, q)))
            prim.GetAttribute("velocity").Set(Gf.Vec3f(*map(float, vel)))
        back = -0.12 * vel             # 부딪힌 물이 노즐 쪽·위로 튄다
        self.emitters[-1].GetAttribute("position").Set(Gf.Vec3f(*map(float, pos[-1])))
        self.emitters[-1].GetAttribute("velocity").Set(Gf.Vec3f(float(back[0]), float(back[1]), 0.8))

    def update(self, dt, origin, direction):
        """노즐 끝 위치와 분사 방향(World)을 받아 프레임마다 호출한다. 물줄기가 노즐에서 열원까지 뻗고, 정지하면 노즐 쪽부터 끊긴다."""
        if self.target is None:
            return
        from pxr import Sdf
        with Sdf.ChangeBlock():
            self._step(dt, np.asarray(origin, float), np.asarray(direction, float))

    def _step(self, dt, origin, direction):
        self._place(origin, direction)
        self.head = min(self.duration, self.head + dt)
        if not self.on:
            self.tail += dt
        for i, prim in enumerate(self.emitters):
            t = self.duration * min(1.0, i / (EMITTERS - 1))
            want = self.tail <= t <= self.head + 1e-9
            if want != self._enabled[i]:
                prim.GetAttribute("enabled").Set(want)
                self._enabled[i] = want
        if not self.on and self.tail > self.duration:
            self.target = None
