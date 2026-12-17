"""물 분사 단위 시험: 동그란 열원 하나를 놓고, 새 Spot의 노즐을 자동으로 조준해 물줄기를 분사한다.
연동: water_spray.py, spot_arm_excavate_bridge.py의 팔·갈퀴·소화 킷 부착 함수, rl/.assets/spot.usd. ROS 토픽 없음.
Spot은 물리를 끄고 세워 둔다(보행·굴착 없음). 새 장면을 만들므로 열려 있던 장면은 먼저 저장한다.
실행: bash isaac_sim/launch_isaac.sh --exec "$PWD/isaac_sim/test_water_spray.py"  또는 Script Editor에서 Run
"""
import asyncio
import builtins
import importlib
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

# ───────── 설정 ─────────
SOURCE_XYZ = (1.65, 0.25, 0.09)    # 열원 중심 (World, m). Spot 몸통 중심이 (0, 0)
SOURCE_RADIUS_M = 0.09
SOURCE_TEMP_C = 300                # semantic 온도 라벨 (INTERFACE_SPEC 노출 잔불 범위)
ARM_DEG = {"sh1": -140.0, "el0": 150.0}   # 분사 자세. sh0·wr0는 열원에 맞춰 자동 계산
SPRAY_ON_S, SPRAY_OFF_S = 6.0, 2.0      # 분사·정지 반복 (시뮬레이션 시간 기준)
BODY_Z = 0.70                      # 다리를 편 자세에서 발이 바닥에 닿는 높이


def _isaac_dir():
    here = [Path(__file__).resolve().parent] if "__file__" in globals() else []
    for d in here + [Path.home() / "Fire_Digger/isaac_sim", Path.home() / "rokey3_ws/Fire_Digger/isaac_sim"]:
        if (d / "water_spray.py").is_file():
            return d
    raise FileNotFoundError("isaac_sim/water_spray.py 없음")


def _material(stage, name, color, emissive=None):
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    if emissive:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _build_scene(stage, isaac_dir):
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(350)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1500)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(45, 20, 0))

    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(_material(stage, "Soil", (0.07, 0.06, 0.05)))

    ball = UsdGeom.Sphere.Define(stage, "/World/HeatSource")
    ball.CreateRadiusAttr(SOURCE_RADIUS_M)
    ball.AddTranslateOp().Set(Gf.Vec3d(*SOURCE_XYZ))
    UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(
        _material(stage, "Hot", (0.5, 0.08, 0.02), emissive=(3.0, 0.5, 0.05)))
    from isaacsim.core.utils.semantics import add_labels
    add_labels(ball.GetPrim(), ["exposed_ember"], instance_name="class")
    add_labels(ball.GetPrim(), [str(SOURCE_TEMP_C)], instance_name="temperature")

    spot = stage.DefinePrim("/World/Spot", "Xform")
    spot.GetReferences().AddReference(str(isaac_dir / "rl/.assets/spot.usd"))
    xf = UsdGeom.Xformable(spot)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, BODY_Z))
    for prim in Usd.PrimRange(spot):       # 물리를 꺼 세워 둔다 (Flow는 Play가 필요하다)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)


async def _wait_until_ready(app, ctx):
    """Isaac이 첫 화면을 그릴 때까지 기다린다. --exec로 켠 직후 새 장면을 열면 렌더러 초기화와 겹쳐 크래시한다."""
    from omni.kit.viewport.utility import get_active_viewport, next_viewport_frame_async
    while ctx.get_stage() is None or ctx.get_stage_state() != omni.usd.StageState.OPENED or get_active_viewport() is None:
        await app.next_update_async()
    try:
        await asyncio.wait_for(next_viewport_frame_async(get_active_viewport()), 60)
    except asyncio.TimeoutError:
        print("[water_test] 첫 화면을 60초 동안 기다렸지만 나오지 않아 그대로 진행합니다.", flush=True)
    for _ in range(30):
        await app.next_update_async()


class WaterSprayTest:
    def __init__(self):
        self.sub = None
        self.spray = None
        self.t = 0.0

    async def setup(self):
        isaac_dir = _isaac_dir()
        if str(isaac_dir) not in sys.path:
            sys.path.insert(0, str(isaac_dir))
        import spot_arm_excavate_bridge as bridge
        import water_spray
        importlib.reload(bridge)
        importlib.reload(water_spray)      # Script Editor 재실행 시 수정 내용 반영

        app, ctx = omni.kit.app.get_app(), omni.usd.get_context()
        timeline = omni.timeline.get_timeline_interface()
        await _wait_until_ready(app, ctx)
        timeline.stop()
        await app.next_update_async()
        await ctx.new_stage_async()
        stage = ctx.get_stage()
        _build_scene(stage, isaac_dir)

        body = "/World/Spot/body"
        joints = bridge._build_arm_and_rake_rig(stage, body)
        hose = bridge._attach_suppression_kit(stage, body)
        if hose is None:
            raise RuntimeError("소화 킷이 없어 시험할 수 없습니다 (rl/.assets/suppression 확인)")
        aim = water_spray.NozzleAim.from_stage(stage, body, joints)
        pose = {**bridge.STOW_DEG, "wr0": 0.0, **ARM_DEG}
        q, miss = aim.solve([math.radians(pose[k]) for k in aim.KEYS], np.array(SOURCE_XYZ) - (0, 0, BODY_Z))
        for key, angle in zip(aim.KEYS, q):
            joints[key][0].Set(math.degrees(angle))
        origin, direction = aim.tip(q)
        self.nozzle = origin + (0, 0, BODY_Z), direction
        self.spray = water_spray.WaterSpray(stage)
        sh0, wr0 = math.degrees(q[0]), math.degrees(q[4])
        for _ in range(60):                # 새 팔 자세에 맞춰 호스를 늘어뜨린다
            hose.update(1 / 60)
        print(f"[water_test] 조준 sh0={sh0:.1f}° wr0={wr0:.1f}° · 물줄기와 열원 중심 거리 {miss * 1000:.1f} mm "
              f"· {'PASS' if miss < SOURCE_RADIUS_M else 'FAIL'}", flush=True)

        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[1.5, 2.6, 1.15], target=[0.75, 0.0, 0.55], camera_prim_path="/OmniverseKit_Persp")
        ctx.get_selection().clear_selected_prim_paths()
        self.sub = app.get_update_event_stream().create_subscription_to_pop(self.on_update, name="water_spray_test")
        timeline.set_looping(False)
        timeline.set_end_time(1e6)
        for _ in range(30):
            await app.next_update_async()
        timeline.play()
        print(f"[water_test] 분사 {SPRAY_ON_S:.0f}초 · 정지 {SPRAY_OFF_S:.0f}초 반복", flush=True)

    def on_update(self, event):
        if not omni.timeline.get_timeline_interface().is_playing():
            return
        try:
            dt = min(event.payload["dt"], 0.1)
            spraying = self.t % (SPRAY_ON_S + SPRAY_OFF_S) < SPRAY_ON_S
            if spraying and not self.spray.on:
                self.spray.start(SOURCE_XYZ, SOURCE_RADIUS_M)
            elif not spraying and self.spray.on:
                self.spray.stop()
            self.spray.update(dt, *self.nozzle)
            self.t += dt
        except Exception:
            traceback.print_exc()
            self.cleanup()

    def cleanup(self):
        if self.sub is not None:
            self.sub.unsubscribe()
            self.sub = None


def main():
    old = getattr(builtins, "_fire_digger_water_test", None)
    if old is not None:
        old.cleanup()
    test = builtins._fire_digger_water_test = WaterSprayTest()

    async def run():
        try:
            await test.setup()
        except Exception:
            test.cleanup()
            traceback.print_exc()
            print("[water_test] 준비 실패", flush=True)

    asyncio.ensure_future(run())


if __name__ == "__main__":
    main()
