"""실제 지형(v2-low, 탄 나무 포함)에서 열원 좌표를 받아 Spot이 다가가 굴착하고, 굴착한 자세에서 바로 물을 분사하는 시험.
연동: runtime/spray_demo.py, water_spray.py, spot_arm_excavate_bridge.py(RL 보행). 외부 ROS 명령은 받지 않는다.
실행: FIRE_DIGGER_SPRAY_TARGET="0.747,-7.454,-0.646" bash isaac_sim/launch_isaac.sh --exec "$PWD/isaac_sim/test_spray_terrain.py"
좌표 대신 잔불 이름(Ember_04)도 되고, 생략하면 낙엽에 묻힌 Ember_00이다. 출발점은 열원 3 m 밖에서 자동으로 고르며 FIRE_DIGGER_SPRAY_SPAWN="x,y"로 지정할 수 있다.
"""
import asyncio
import builtins
import importlib
import json
import math
import os
import runpy
import sys
import traceback
from pathlib import Path

import omni.kit.app
import omni.timeline
import omni.usd

DEFAULT_TARGET = "Ember_00"
START_M = 3.0                      # 출발점과 열원의 거리
CLEARANCE_M = 0.8                  # 직진 경로와 장애물 사이 여유
ROOT = next(d for d in ([Path(__file__).resolve().parent] if "__file__" in globals() else [])
            + [Path.home() / "Fire_Digger/isaac_sim", Path.home() / "rokey3_ws/Fire_Digger/isaac_sim"]
            if (d / "runtime/spray_demo.py").is_file())
WORLD = ROOT / "postfire_world_refined_smooth_v2_low"
SCENE = WORLD / "effects_litter/Smooth_Trees.usda"


def read_target(text):
    """"x,y,z" 또는 잔불 이름을 map 좌표로 바꾼다."""
    if "," in text:
        xyz = tuple(float(v) for v in text.split(","))
        if len(xyz) != 3:
            raise ValueError(f"좌표는 x,y,z 세 값이어야 합니다: {text}")
        return xyz
    embers = json.loads((WORLD / "effects_litter/embers_gt.json").read_text())["embers"]
    found = next((e for e in embers if e["id"] == text), None)
    if found is None:
        raise ValueError(f"{text} 없음. 사용 가능: {[e['id'] for e in embers]}")
    return found["x"], found["y"], found["z"]


def pick_start(target, height):
    """열원까지 직선 경로에 장애물이 없고 가장 완만한 출발점 (x, y)."""
    gt = json.loads((WORLD / "world_gt.json").read_text())
    trees = json.loads((WORLD / "effects_litter/trees_gt.json").read_text())["trees"]
    blocks = [(o["x"], o["y"], o.get("length_m", 0) / 2 or o["radius_m"])
              for group in (gt["rocks"], gt["logs"], gt["stumps"], trees) for o in group]
    best = None
    for k in range(36):
        a = math.radians(10 * k)
        path = [(target[0] + r / 10 * math.cos(a), target[1] + r / 10 * math.sin(a))
                for r in range(5, int(START_M * 10) + 1)]
        if max(abs(v) for v in path[-1]) > 9.0:
            continue
        if any(math.hypot(x - bx, y - by) < br + CLEARANCE_M for x, y in path for bx, by, br in blocks):
            continue
        z = [height(x, y) for x, y in path]
        steep = max(abs(b - a) for a, b in zip(z, z[5:]))
        if best is None or steep < best[0]:
            best = steep, path[-1]
    if best is None:
        raise RuntimeError("장애물 없는 직선 경로가 없습니다. FIRE_DIGGER_SPRAY_SPAWN으로 출발점을 지정하세요.")
    return best[1]


async def open_world(app, ctx):
    """렌더러가 준비된 뒤 지형을 연다. 준비 전에 장면을 바꾸면 Isaac이 크래시한다."""
    from omni.kit.viewport.utility import get_active_viewport, next_viewport_frame_async
    from pxr import UsdGeom
    while ctx.get_stage() is None or ctx.get_stage_state() != omni.usd.StageState.OPENED or get_active_viewport() is None:
        await app.next_update_async()
    await asyncio.wait_for(next_viewport_frame_async(get_active_viewport()), 90)
    for _ in range(30):
        await app.next_update_async()
    omni.timeline.get_timeline_interface().stop()
    await ctx.new_stage_async()
    stage = ctx.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.GetReferences().AddReference(str(SCENE), "/World")
    if not stage.GetPrimAtPath("/World/PostFireWorld/Terrain"):
        raise RuntimeError(f"지형을 열지 못했습니다: {SCENE}")
    for _ in range(5):
        await app.next_update_async()
    while ctx.get_stage_loading_status()[2]:
        await app.next_update_async()
    return stage


async def setup():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import spot_arm_excavate_bridge as bridge_mod
    import water_spray
    importlib.reload(bridge_mod)
    importlib.reload(water_spray)
    target = read_target(os.environ.get("FIRE_DIGGER_SPRAY_TARGET", DEFAULT_TARGET))
    app, ctx = omni.kit.app.get_app(), omni.usd.get_context()
    stage = await open_world(app, ctx)

    height = bridge_mod._smooth_height(WORLD)
    text = os.environ.get("FIRE_DIGGER_SPRAY_SPAWN")
    start = tuple(float(v) for v in text.split(",")) if text else pick_start(target, height)
    yaw = math.atan2(target[1] - start[1], target[0] - start[0])
    print(f"[spray_test] 열원 {tuple(round(v, 3) for v in target)} · 출발 ({start[0]:.2f}, {start[1]:.2f})", flush=True)

    bridge = bridge_mod.SpotArmExcavateBridge(WORLD, start, spawn_yaw=yaw)
    builtins._fire_digger_arm_bridge = bridge
    demo = bridge.local_demo = runpy.run_path(str(ROOT / "runtime/spray_demo.py"))["SprayDemo"](target)
    await bridge.setup()
    demo.connect(stage, bridge, bridge_mod._find_body_path(stage, bridge_mod.SPOT_PATH),
                 water_spray.NozzleAim, water_spray.WaterSpray)

    # 열원과 로봇이 함께 보이도록 진행 방향의 옆에서 본다.
    from isaacsim.core.utils.viewports import set_camera_view
    c, s = math.cos(yaw), math.sin(yaw)
    look = [target[0] - 0.6 * c, target[1] - 0.6 * s, target[2] + 0.35]
    eye = [look[0] + 0.7 * c - 2.2 * s, look[1] + 0.7 * s + 2.2 * c, 0.0]
    eye[2] = max(height(eye[0], eye[1]) + 1.0, look[2] + 0.7)
    set_camera_view(eye=eye, target=look, camera_prim_path="/OmniverseKit_Persp")
    for _ in range(30):
        await app.next_update_async()
    omni.timeline.get_timeline_interface().play()
    print("[spray_test] Play · 접근 시작 (다시 보려면 Stop 후 Play)", flush=True)


def main():
    old = getattr(builtins, "_fire_digger_arm_bridge", None)
    if old is not None:
        old.cleanup()
        builtins._fire_digger_arm_bridge = None

    async def run():
        try:
            await setup()
        except Exception:
            traceback.print_exc()
            print("[spray_test] 준비 실패", flush=True)

    asyncio.ensure_future(run())


if __name__ == "__main__":
    main()
