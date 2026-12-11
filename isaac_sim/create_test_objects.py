"""열감지 검증용 고열 물체 여러 개 생성 (큐브·구·원기둥·원뿔·캡슐): create_test_cube.py 를 일반화. 모양·위치·크기·색·온도는 OBJECTS 로 지정.
연동: semantic 라벨 class=exposed_ember, temperature=<TEMP_C> (create_embers.py와 같은 방식) → check_thermal_pipeline.py 가 ROOT 아래를 자동 검사.
Script Editor 실행. 바닥에 붙여 놓음. 충돌체 없음(로봇 주행 방해 안 함). 재실행 시 ROOT 전체를 지우고 다시 만듦.
온도: 시각 검증용으로 150~900°C로 넓게 벌림 (명세 2.2 범위 220~380 밖). check_thermal_pipeline.py THERMAL_MODE="wide" 와 같이 사용.
"""
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdShade

# ---------------- 설정 ----------------
ROOT = "/World/TestHotObjects"
LOOKS = "/World/Looks/TestHotObjects"
OLD_CUBE = "/World/TestHotCube"     # create_test_cube.py 결과 — 같은 자리라 겹치므로 삭제
EMBER_LABEL = "exposed_ember"       # INTERFACE_SPEC 1.2 semantic class
# shape: cube | sphere | cylinder | cone | capsule
# size_m: cube=한 변, sphere=지름, cylinder/cone/capsule=(지름, 높이)
# temp_c: 테스트용 넓은 범위 150~900°C (온도 차이가 열화상·semantic 색에 분명히 보이게).
#         명세 2.2 매핑(220~380°C)으로 검사하면 범위 밖 값은 잘림 → check_thermal_pipeline.py THERMAL_MODE="spec"
OBJECTS = [
    {"name": "Cube",     "shape": "cube",     "xy": (2.0, 0.0),   "size_m": 0.3,         "color": (0.9, 0.05, 0.02), "temp_c": 900},
    {"name": "Sphere",   "shape": "sphere",   "xy": (-2.0, 2.5),  "size_m": 0.3,         "color": (1.0, 0.35, 0.0),  "temp_c": 500},
    {"name": "Cylinder", "shape": "cylinder", "xy": (0.5, -3.0),  "size_m": (0.2, 0.3),  "color": (0.8, 0.1, 0.1),   "temp_c": 300},
    {"name": "Cone",     "shape": "cone",     "xy": (-3.0, -2.0), "size_m": (0.3, 0.3),  "color": (1.0, 0.2, 0.05),  "temp_c": 700},
    {"name": "Capsule",  "shape": "capsule",  "xy": (3.5, 3.0),   "size_m": (0.15, 0.3), "color": (0.95, 0.5, 0.0),  "temp_c": 150},
]
EMISSIVE_SCALE = 3.0                # 색 × 이 값 = 발광 (어두운 곳에서도 RGB에 보이게)


def _apply_label(prim, label, instance_name="class"):
    try:  # Isaac Sim 5.x
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name=instance_name)
    except ImportError:  # 구버전 API
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label=instance_name)


def _make_shape(stage, path, shape, size, u):
    """기본 도형을 만들고 (prim, 바닥에서 중심까지 높이[m]) 반환. 모든 도형 축은 Z(위)."""
    if shape == "cube":
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(size * u)
        return g, size / 2
    if shape == "sphere":
        g = UsdGeom.Sphere.Define(stage, path)
        g.CreateRadiusAttr(size / 2 * u)
        return g, size / 2
    dia, h = size
    cls = {"cylinder": UsdGeom.Cylinder, "cone": UsdGeom.Cone, "capsule": UsdGeom.Capsule}[shape]
    g = cls.Define(stage, path)
    g.CreateRadiusAttr(dia / 2 * u)
    g.CreateHeightAttr(h * u)       # capsule: 원통부 높이 (전체 = h + 지름)
    g.CreateAxisAttr(UsdGeom.Tokens.z)
    return g, (h / 2 + dia / 2) if shape == "capsule" else h / 2


def _material(stage, name, color):
    path = f"{LOOKS}/{name}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(c * EMISSIVE_SCALE for c in color)))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def create_objects():
    stage = omni.usd.get_context().get_stage()
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    for p in (ROOT, LOOKS, OLD_CUBE):
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
            if p == OLD_CUBE:
                print(f"[test_obj] {OLD_CUBE} 삭제 (Cube가 같은 자리에 새로 생김)")
    UsdGeom.Xform.Define(stage, ROOT)

    for o in OBJECTS:
        path = f"{ROOT}/{o['name']}"
        geom, center_h = _make_shape(stage, path, o["shape"], o["size_m"], u)
        prim = geom.GetPrim()
        UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(o["xy"][0] * u, o["xy"][1] * u, center_h * u))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(_material(stage, o["name"], o["color"]))
        _apply_label(prim, EMBER_LABEL)
        _apply_label(prim, str(o["temp_c"]), instance_name="temperature")
        print(f"[test_obj] {path} {o['shape']} xy={o['xy']} size={o['size_m']} temp={o['temp_c']}°C")
    print(f"[test_obj] {len(OBJECTS)}개 생성 완료 → check_thermal_pipeline.py 실행")


create_objects()
