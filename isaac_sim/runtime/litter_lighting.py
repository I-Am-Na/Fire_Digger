"""낙엽 장면의 연기 탐지 비교를 위해 하늘·지면·탄화 목재의 색과 조명을 조정한다.
V2-low는 capture_smoke_dataset의 pilot 조명과 탄화 토양색을 기준으로 지면 명암을 줄인다.
기본은 세션 보정이며 직접 열기용 장면에는 시각 속성만 별도 USD 레이어로 저장한다.
"""
from pathlib import Path
import tempfile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

ROOT = "/World/PostFireWorld"
LOOK = "Smooth_Lighting.usdc"
# capture_smoke_dataset.py의 pilot_near_orbit 촬영값. 앱 없이 USD를 편집할 때 사용한다.
PILOT_SUN = (1200., (-42., 25., 0.), 260., (.55, .65, .78))


def save_tree_lighting(scene):
    """원본 색에서 다시 계산한다. 나무와 다른 하위 레이어는 그대로 둔다."""
    scene = Path(scene).resolve()
    target = scene.with_name(LOOK)
    stage = Usd.Stage.Open(str(scene))
    layer = stage.GetRootLayer()
    if layer.dirty:
        raise RuntimeError("저장되지 않은 장면 변경이 있습니다.")
    if "./" + LOOK in layer.subLayerPaths:
        stage.MuteLayer(str(target))
    darken_background(stage, capture_sun=PILOT_SUN)
    with tempfile.TemporaryDirectory(dir=scene.parent) as folder:
        temp = Path(folder) / LOOK
        if not stage.GetSessionLayer().Export(str(temp)):
            raise RuntimeError("조명 레이어 저장 실패")
        temp.replace(target)
    if "./" + LOOK not in layer.subLayerPaths:
        layer.subLayerPaths.insert(0, "./" + LOOK)
        if not layer.Save():
            raise RuntimeError("나무 장면 조명 레이어 연결 실패")


def apply_lighting(stage, scene, *, enabled, capture_sun):
    """기본 조명은 한 번만 적용하고 비교 모드는 원본 지형에서 시작한다."""
    target = str(Path(scene).resolve().with_name(LOOK))
    if any(layer.realPath == target for layer in stage.GetUsedLayers()):
        if enabled and capture_sun == PILOT_SUN:
            print("[Smooth] 저장된 지형 색상과 촬영 조명 사용")
            return
        stage.MuteLayer(target)
    if enabled:
        darken_background(stage, capture_sun=capture_sun)


def darken_background(stage, *, capture_sun=None):
    dome = UsdLux.DomeLight.Get(stage, "/World/Check/Light")
    terrain = UsdGeom.Mesh.Get(stage, ROOT + "/Terrain")
    colors = terrain.GetDisplayColorAttr()
    # 색을 읽는 기존 BurntSoil 셰이더를 유지하고 밝은 재와 흙의 명암 차이를 남긴다.
    source = np.asarray(colors.Get(), dtype=np.float32)
    gray = source @ np.array([.2126, .7152, .0722], dtype=np.float32)
    if capture_sun is None:
        soil = (.75 * source + .25 * gray[:, None]) * np.array([.43, .46, .48], dtype=np.float32)
        dome_power, sky = 310., (.53, .59, .68)
    else:
        sun_power, rotation, dome_power, sky = capture_sun
        # 촬영 장면의 BurntSoil 색에 지형의 명암만 ±15% 범위에서 남긴다.
        tone = np.clip(1. + (gray - gray.mean()), .85, 1.15)
        soil = tone[:, None] * np.array([.035, .028, .022], dtype=np.float32)
    # 확산색 텍스처만 변경한다. 노멀·오클루전·알파는 그대로 둔다.
    textures = set()
    for group in ("Logs", "Stumps"):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(ROOT + "/" + group)):
            if prim.GetTypeName() != "Shader":
                continue
            diffuse = prim.GetAttribute("inputs:diffuseColor")
            for path in diffuse.GetConnections() if diffuse else ():
                tex = stage.GetPrimAtPath(path.GetPrimPath())
                if tex and tex.GetAttribute("info:id").Get() == "UsdUVTexture":
                    textures.add(tex)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        dome.CreateIntensityAttr().Set(float(dome_power))
        dome.CreateColorAttr().Set(Gf.Vec3f(*sky))
        if capture_sun is not None:
            sun = UsdLux.DistantLight.Define(stage, "/World/Check/SmokeSun")
            sun.CreateIntensityAttr().Set(float(sun_power))
            sun.CreateAngleAttr().Set(1.)
            sun.CreateColorAttr().Set(Gf.Vec3f(1., .96, .88))
            UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(*rotation))
            stage.GetPrimAtPath(ROOT + "/Looks/BurntSoil/Shader").GetAttribute("inputs:roughness").Set(.97)
            # 원본 알파와 노멀은 유지하고 햇빛에 밝아지는 낙엽의 색만 줄인다.
            leaf = stage.GetPrimAtPath(ROOT + "/Looks/LeafAtlas/Tex_color")
            leaf.GetAttribute("inputs:scale").Set(Gf.Vec4f(.48, .48, .48, 1.))
        colors.Set(Vt.Vec3fArray.FromNumpy(soil))
        for tex in textures:
            attr = tex.CreateAttribute("inputs:scale", Sdf.ValueTypeNames.Float4, custom=False)
            attr.Set(Gf.Vec4f(.39, .36, .33, 1.))
    mode = f"촬영 조명 · 태양 {sun_power:g}" if capture_sun is not None else "기존 조명"
    print(f"[Smooth] {mode} · 돔 {dome_power:g} · 회갈색 지면 · 목재 텍스처 {len(textures)}개")
