"""Flow(omni.flowusd) 불 효과 1개 생성: 내장 Fire 프리셋(cm·Y-up)을 현재 스테이지(m·Z-up)에 맞게 축소·회전 복사. 높이 약 2m 목표.
연동: omni.flowusd / omni.usd.schema.flow (Isaac Sim 5.1 extscache). ROS 토픽 없음.
semantic 라벨: class=exposed_ember, temperature=400 (create_embers.py와 같은 방식). Flow 부피가 semantic 영상에 찍히는지는 check_semantic_camera.py로 확인 필요.
Script Editor에서 실행 후 Play(▶) 해야 불이 시뮬레이션됨. 크기는 FIRE_RADIUS_M, 위치는 FIRE_XYZ 로 조정.
"""
import asyncio
import glob
import os

import carb.settings
import omni.kit.app
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom

# ---------------- 설정 ----------------
FIRE_PATH = "/World/FlowFire"
FIRE_XYZ = (2.0, 0.0, 0.0)          # 불 위치 (map/world, m). Spot 스폰(0,0) 전방 2m
FIRE_RADIUS_M = 0.4                 # 방출구 반지름. 불꽃 높이는 대략 이 값의 수 배 → 2m 목표 (20cm는 0.04)
RENDER_ATTENUATION = None           # None=프리셋값(0.05). 불이 너무 투명/진하면 숫자로 지정해 조정
EMBER_LABEL = "exposed_ember"       # INTERFACE_SPEC 1.2 semantic class (create_embers.py와 동일)
FIRE_TEMP_C = 400                   # 고정 온도 라벨 (°C)
FLOW_LAYER = 7                      # Flow 레이어 번호. 스테이지의 다른 Flow 효과(기본 layer 0)와 시뮬레이션·블록을 공유하지 않게 분리

PRESET_RADIUS = 10.0                # 프리셋 원래 반지름 (cm 단위 스테이지 기준)


def _preset_path():
    root = os.path.expanduser("~/isaacsim/extscache")
    hits = sorted(glob.glob(os.path.join(root, "omni.flowusd-*", "data", "presets", "Fire", "Fire.usda")))
    if not hits:
        raise FileNotFoundError(f"Fire.usda 프리셋 없음: {root}/omni.flowusd-*/data/presets/Fire/")
    return hits[-1]


def _enable_flow():
    mgr = omni.kit.app.get_app().get_extension_manager()
    for ext in ("omni.usd.schema.flow", "omni.flowusd"):
        if not mgr.is_extension_enabled(ext):
            mgr.set_extension_enabled_immediate(ext, True)
    s = carb.settings.get_settings()
    for key in ("/rtx/flow/enabled", "/rtx/flow/rayTracedTranslucencyEnabled",
                "/rtx/flow/rayTracedReflectionsEnabled", "/rtx/flow/pathTracingEnabled"):
        s.set(key, True)


def _apply_label(prim, label, instance_name="class"):
    try:  # Isaac Sim 5.x
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name=instance_name)
    except ImportError:  # 구버전 API
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label=instance_name)


def _yup_to_zup(v):
    return Gf.Vec3f(v[2], v[0], v[1])   # flowusd 프리셋 명령과 같은 변환


def _scale(prim, name, k):
    a = prim.GetAttribute(name)
    if a and a.HasAuthoredValue():
        v = a.Get()
        a.Set(type(v)(v * k) if not isinstance(v, Gf.Vec3f) else v * k)


async def create_fire():
    _enable_flow()
    stage = omni.usd.get_context().get_stage()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    zup = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z

    if stage.GetPrimAtPath(FIRE_PATH).IsValid():
        # 같은 프레임에 삭제+재생성하면 Flow 플러그인이 'duplicate prim event' 후 emitter를 지워 불이 안 보임
        # → 삭제를 Flow가 처리하도록 몇 프레임 기다린 뒤 다시 만든다
        stage.RemovePrim(FIRE_PATH)
        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()
    if not stage.GetPrimAtPath("/World").IsValid():
        UsdGeom.Xform.Define(stage, "/World")

    # 프리셋 /Fire 를 그대로 복사 (속성 100여 개 유지)
    src = Sdf.Layer.FindOrOpen(_preset_path())
    if not Sdf.CopySpec(src, "/Fire", stage.GetRootLayer(), FIRE_PATH):
        raise RuntimeError("Fire 프리셋 복사 실패")

    # 길이 배율: 프리셋 1단위(cm) → 스테이지 단위, 그리고 원하는 반지름으로 축소.
    # 가속도·속도·길이를 같은 배율로 줄이면 시간 척도는 그대로라 모양이 비슷하게 유지됨.
    k = (FIRE_RADIUS_M / mpu) / PRESET_RADIUS

    root = stage.GetPrimAtPath(FIRE_PATH)
    emitter = stage.GetPrimAtPath(f"{FIRE_PATH}/flowEmitterSphere")
    sim = stage.GetPrimAtPath(f"{FIRE_PATH}/flowSimulate")
    adv = stage.GetPrimAtPath(f"{FIRE_PATH}/flowSimulate/advection")
    summ = stage.GetPrimAtPath(f"{FIRE_PATH}/flowSimulate/summaryAllocate")
    ray = stage.GetPrimAtPath(f"{FIRE_PATH}/flowRender/rayMarch")

    _scale(emitter, "radius", k)
    _scale(sim, "densityCellSize", k)
    # buoyancyPerTemp는 배율 없음: 부력 = buoyancyPerTemp × 온도 × (-gravity) 이므로 gravity만 줄이면 됨 (둘 다 줄이면 k² 로 약해져 불이 안 올라감)
    _scale(summ, "speedThreshold", k)
    g = adv.GetAttribute("gravity").Get() * k
    vel = emitter.GetAttribute("velocity").Get() * k
    if zup:
        g, vel = _yup_to_zup(g), _yup_to_zup(vel)
    adv.GetAttribute("gravity").Set(g)
    emitter.GetAttribute("velocity").Set(vel)

    # 레이어 분리: 같은 layer의 FlowSimulate가 둘이면 설정·블록(최대 4096)을 공유해 이 불이 안 보일 수 있음
    for prim in Usd.PrimRange(root):
        a = prim.GetAttribute("layer")
        if a:
            a.Set(FLOW_LAYER)
    others = [str(p.GetPath()) for p in stage.Traverse()
              if p.GetTypeName() == "FlowSimulate" and not str(p.GetPath()).startswith(FIRE_PATH)]
    if others:
        print(f"[flow_fire] 참고: 다른 Flow 시뮬레이션이 있음 {others} — 무겁거나 'Maximum Flow blocks' 경고가 나면 지우세요.")

    if RENDER_ATTENUATION is not None:
        ray.GetAttribute("attenuation").Set(float(RENDER_ATTENUATION))

    # 위치: 방출구 중심을 바닥 위 반지름 높이에
    r = FIRE_RADIUS_M / mpu
    xf = UsdGeom.Xformable(root)
    xf.ClearXformOpOrder()
    x, y, z = (v / mpu for v in FIRE_XYZ)
    xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z + r) if zup else Gf.Vec3d(x, z + r, -y))

    _apply_label(root, EMBER_LABEL)
    _apply_label(root, str(FIRE_TEMP_C), instance_name="temperature")

    print(f"[flow_fire] 생성: {FIRE_PATH} pos={FIRE_XYZ} radius={FIRE_RADIUS_M}m label={EMBER_LABEL} temp={FIRE_TEMP_C}°C "
          f"cell={sim.GetAttribute('densityCellSize').Get() * mpu * 1000:.1f}mm (배율 k={k:.4f}). Play(▶)를 누르세요.")


asyncio.ensure_future(create_fire())
