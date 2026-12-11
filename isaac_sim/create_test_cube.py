"""열감지 검증용 빨간 큐브 1개 생성: Flow 불 대신 형상(메시)이 있는 고열원으로 semantic·depth 파이프라인을 확인.
연동: semantic 라벨 class=exposed_ember, temperature=400 (create_flow_fire.py·create_embers.py와 같은 방식) → check_thermal_pipeline.py(TARGET 기본값).
Script Editor 실행. 크기 CUBE_SIZE_M, 위치 CUBE_XY 로 조정. 충돌체 없음(로봇 주행 방해 안 함).
"""
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdShade

# ---------------- 설정 ----------------
CUBE_PATH = "/World/TestHotCube"
CUBE_XY = (2.0, 0.0)                # 위치 (map/world, m). Spot 스폰(0,0) 전방 2m — FlowFire와 같은 자리
CUBE_SIZE_M = 0.3                   # 한 변 길이. 바닥에 붙여 놓음 (중심 높이 = 한 변/2)
COLOR = (0.9, 0.05, 0.02)           # 빨강
EMISSIVE = (4.0, 0.3, 0.0)          # 약한 발광 (어두운 곳에서도 RGB에 보이게)
EMBER_LABEL = "exposed_ember"       # INTERFACE_SPEC 1.2 semantic class
TEMP_C = 400                        # 온도 라벨 (°C). 명세 2.2 범위는 220~380 → 열화상 강도는 255로 잘림
MAT_PATH = "/World/Looks/TestHotCubeMat"


def _apply_label(prim, label, instance_name="class"):
    try:  # Isaac Sim 5.x
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name=instance_name)
    except ImportError:  # 구버전 API
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label=instance_name)


def create_cube():
    stage = omni.usd.get_context().get_stage()
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    for p in (CUBE_PATH, MAT_PATH):
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)

    cube = UsdGeom.Cube.Define(stage, CUBE_PATH)
    cube.CreateSizeAttr(CUBE_SIZE_M * u)
    UsdGeom.XformCommonAPI(cube.GetPrim()).SetTranslate(
        Gf.Vec3d(CUBE_XY[0] * u, CUBE_XY[1] * u, CUBE_SIZE_M / 2 * u))

    mat = UsdShade.Material.Define(stage, MAT_PATH)
    sh = UsdShade.Shader.Define(stage, f"{MAT_PATH}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLOR))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*EMISSIVE))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

    _apply_label(cube.GetPrim(), EMBER_LABEL)
    _apply_label(cube.GetPrim(), str(TEMP_C), instance_name="temperature")
    print(f"[test_cube] 생성: {CUBE_PATH} xy={CUBE_XY} size={CUBE_SIZE_M}m label={EMBER_LABEL} temp={TEMP_C}°C")


create_cube()
