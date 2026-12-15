"""나무 에셋 변환: glb(freemater "Dead Tree" dead-tree-6795fa) → USD. 단위 m·Z-up으로 맞추고 변환 후 크기(bbox)를 출력.
연동: omni.kit.asset_converter (Isaac Sim 5.1 내장). 결과 USD는 나무 배치 스크립트(create_trees.py, 예정)가 reference로 사용.
Script Editor 실행 (Play 불필요). 에셋은 재배포 조건이 불명확 → glb·변환 USD 모두 git 커밋 금지.
"""
import asyncio
import os

import omni.kit.asset_converter as ac
from pxr import Usd, UsdGeom

# ---------------- 설정 ----------------
ISAAC_SIM_DIR = os.path.expanduser("~/rokey3_ws/Fire_Digger/isaac_sim")
SRC = os.path.join(ISAAC_SIM_DIR, "dead-tree-6795fa.glb")
DST = os.path.join(ISAAC_SIM_DIR, "assets", "dead_tree", "dead_tree.usd")


def _report(path):
    """변환 결과의 단위·축·bbox(크기)를 출력해 스케일이 맞는지 확인."""
    stage = Usd.Stage.Open(path)
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    up = UsdGeom.GetStageUpAxis(stage)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    size = [(box.GetMax()[i] - box.GetMin()[i]) * mpu for i in range(3)]
    n_mesh = sum(1 for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    print(f"[tree_conv] metersPerUnit={mpu} upAxis={up} 메시 {n_mesh}개 defaultPrim={stage.GetDefaultPrim().GetPath()}")
    print(f"[tree_conv] 크기(m) X={size[0]:.2f} Y={size[1]:.2f} Z={size[2]:.2f}  "
          f"min={tuple(round(v * mpu, 2) for v in box.GetMin())}")
    if up == "Z" and not (1.0 <= size[2] <= 20.0):
        print("[tree_conv] WARN: 나무 높이가 1~20m 밖 → 배치할 때 스케일 조정 필요")


async def convert():
    if not os.path.exists(SRC):
        print(f"[tree_conv] 원본 없음: {SRC}")
        return
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    ctx = ac.AssetConverterContext()
    ctx.use_meter_as_world_unit = True     # glTF 기본 단위 m 유지 (metersPerUnit=1)
    ctx.convert_stage_up_z = True          # 맵(BurntForestFloor)과 같은 Z-up
    ctx.embed_textures = True
    ctx.ignore_camera = True
    ctx.ignore_light = True
    ctx.ignore_animations = True
    task = ac.get_instance().create_converter_task(SRC, DST, None, ctx)
    ok = await task.wait_until_finished()
    if not ok:
        print(f"[tree_conv] 변환 실패: {task.get_status()} {task.get_error_message()}")
        return
    print(f"[tree_conv] 변환 완료 → {DST}")
    _report(DST)


asyncio.ensure_future(convert())
