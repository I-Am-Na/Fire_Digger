"""잔해 에셋 변환: 돌(FBX)·통나무(DAE)·그루터기 2종(.blend) → 크기 1 로 정규화한 USD + 탄 질감 텍스처, 낙엽 아틀라스(LeafSet030) 텍스처 복사.
연동: create_postfire_world.py 가 isaac_sim/assets/debris/{rock_76,log_dry,stump_a,stump_b}.usd·textures/leafset030_* 를 겉모습으로 사용 (충돌은 기존 도형, 숨김).
정규화: 돌 = bbox 중심·반지름 1 → (rx, ry, rz) 배, 통나무 = 긴 축 X·길이 1·반지름 1 → (length, r, r) 배, 그루터기 = 줄기 반지름 1·높이 1·밑면 z=0 → (r, r, h) 배 (뿌리는 줄기 밖으로 퍼짐).
Script Editor 실행 (Stop 상태) 또는 Isaac 밖 Python(pxr 필요). FBX 는 omni.kit.asset_converter(Isaac Sim 5.1), 없으면 Blender 로 대신, .blend 는 Blender(blend_export_usd.py) 필요, DAE 는 직접 읽음. 출처: isaac_sim/assets/CREDITS.md. 원본·결과 git 커밋 금지.
"""

import asyncio
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

# ---------------- 설정 ----------------
SRC_DIR = Path.home() / "Downloads"                                          # 내려받은 원본
OUT_DIR = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/assets/debris"      # 결과 (git 커밋 금지)
BLEND_SCRIPT = Path(__file__).resolve().parent / "blend_export_usd.py" if "__file__" in globals() else \
    Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/blend_export_usd.py"
BLENDER = shutil.which("blender") or "/snap/bin/blender"
CHAR = {"desaturate": 0.8, "brightness": 0.45, "tint": (1.0, 0.93, 0.86)}   # 이끼 초록 → 회갈색으로 빼고 어둡게 (탄 질감)
ROUGHNESS = 0.9
ASSETS = {
    "rock_76": {"src": "assets/76-rock/rock.fbx", "kind": "rock", "diffuse": "assets/76-rock/initialShadingGroup_Base_Color.png",
                "normal": "assets/76-rock/rock_normals.jpg", "occlusion": "assets/76-rock/rock_occlusion.jpg"},
    "log_dry": {"src": "assets/dry_log/dry_log.dae", "kind": "log", "diffuse": "assets/dry_log/log_and_moss_diffuse.png",
                "normal": "assets/dry_log/log_normal.png", "occlusion": "assets/dry_log/log_AO.png"},
    # .blend: 재질·텍스처는 Blender 가 탄 질감으로 바꿔 함께 내보냄 (diffuse 등 지정 안 함)
    "stump_a": {"src": "assets/stump.blend", "object": "stump", "fix": "none", "kind": "stump",
                "char": {"desaturate": 0.5, "brightness": 0.75, "tint": (1.0, 0.95, 0.9)}},      # 원본이 이미 어두움 → 덜 어둡게
    "stump_b": {"src": "assets/treemodel/Overworld-tree-model.blend", "object": "stump1", "fix": "top_cut", "kind": "stump",
                "char": {"desaturate": 0.5, "brightness": 0.8, "tint": (1.0, 0.95, 0.9)}},
    # 텍스처만 (낙엽 아틀라스 4×4 = 16장, opacity 로 잎 모양 오려냄)
    "leafset030": {"kind": "texture", "maps": {"color": "LeafSet030_1K-PNG/LeafSet030_1K-PNG_Color.png",
                                               "opacity": "LeafSet030_1K-PNG/LeafSet030_1K-PNG_Opacity.png",
                                               "normal": "LeafSet030_1K-PNG/LeafSet030_1K-PNG_NormalGL.png",
                                               "roughness": "LeafSet030_1K-PNG/LeafSet030_1K-PNG_Roughness.png"}},
}
NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def _new_stage(path):
    """같은 경로에 다시 써도 되게 (CreateNew 는 파일이 있으면 실패, 열린 레이어는 비움)."""
    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        layer = Sdf.Layer.CreateNew(str(path))
    else:
        layer.Clear()
    return Usd.Stage.Open(layer)


# ======================= DAE (Collada) → USD =======================
def _dae_to_usd(src, dst):
    """삼각형 메시 + 정점별 법선·UV(faceVarying). 단위·up 축은 파일 값 그대로 (m 로 환산)."""
    root = ET.parse(src).getroot()
    unit_el, up_el = root.find(".//c:asset/c:unit", NS), root.find(".//c:asset/c:up_axis", NS)
    unit = float(unit_el.get("meter")) if unit_el is not None else 1.0
    up = (up_el.text.strip() if up_el is not None else "Y_UP")[0]
    st = _new_stage(dst)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z if up == "Z" else UsdGeom.Tokens.y)
    top = UsdGeom.Xform.Define(st, "/Model")
    st.SetDefaultPrim(top.GetPrim())
    mats = {}
    for node in root.iterfind(".//c:node", NS):
        m = node.find("c:matrix", NS)
        if m is not None:
            mats[node.get("id") or node.get("name")] = np.array(m.text.split(), float).reshape(4, 4)
    for gi, geom in enumerate(root.iterfind(".//c:library_geometries/c:geometry", NS)):
        mesh = geom.find("c:mesh", NS)
        srcs = {s.get("id"): np.array(s.find("c:float_array", NS).text.split(), float)
                .reshape(-1, int(s.find(".//c:accessor", NS).get("stride"))) for s in mesh.iterfind("c:source", NS)}
        verts = mesh.find("c:vertices", NS)
        pos = srcs[verts.find("c:input[@semantic='POSITION']", NS).get("source")[1:]]
        M = np.eye(4)                                              # 이 geometry 를 쓰는 노드의 행렬 (열 벡터 규약)
        for node in root.iterfind(".//c:node", NS):
            ig = node.find("c:instance_geometry", NS)
            if ig is not None and ig.get("url") == "#" + geom.get("id"):
                M = mats.get(node.get("id") or node.get("name"), np.eye(4))
        P = (np.c_[pos, np.ones(len(pos))] @ M.T)[:, :3] * unit
        vi, ni, ti = [], [], []
        for tri in mesh.iterfind("c:triangles", NS):
            ins = [(i.get("semantic"), int(i.get("offset")), i.get("source")[1:]) for i in tri.iterfind("c:input", NS)]
            stride = max(o for _, o, _ in ins) + 1
            p = np.array(tri.find("c:p", NS).text.split(), int).reshape(-1, stride)
            for sem, off, sid in ins:
                if sem == "VERTEX":
                    vi.append(p[:, off])
                elif sem == "NORMAL":
                    ni.append(srcs[sid][p[:, off]])
                elif sem == "TEXCOORD" and len(ti) < len(vi):
                    ti.append(srcs[sid][p[:, off], :2])
        if not vi:
            raise RuntimeError(f"{src}: <triangles> 없음 (polylist 는 미지원 → Blender 에서 삼각형으로 내보내기)")
        idx = np.concatenate(vi)
        m = UsdGeom.Mesh.Define(st, f"/Model/Mesh_{gi}")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(idx) // 3, 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx.astype(np.int32)))
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateExtentAttr([Gf.Vec3f(*P.min(axis=0).tolist()), Gf.Vec3f(*P.max(axis=0).tolist())])
        if ni:
            N = np.concatenate(ni) @ M[:3, :3].T
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N.astype(np.float32)))
            m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if ti:
            pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            pv.Set(Vt.Vec2fArray.FromNumpy(np.concatenate(ti).astype(np.float32)))
    st.GetRootLayer().Save()
    return True


# ======================= FBX → USD (Isaac 내장 변환기) =======================
async def _fbx_to_usd(src, dst):
    try:
        import omni.kit.asset_converter as ac
    except ImportError:                                            # Isaac 밖: Blender FBX 가져오기로 대신 (재질은 _wrap 에서 직접 만듦)
        print(f"[debris] {src.name}: omni.kit.asset_converter 없음 → Blender 로 변환")
        return await _blend_to_usd(src, {"object": "*", "fix": "none"}, dst)
    ctx = ac.AssetConverterContext()
    ctx.use_meter_as_world_unit = True
    ctx.convert_stage_up_z = True
    ctx.ignore_camera = True
    ctx.ignore_light = True
    ctx.ignore_animations = True
    if hasattr(ctx, "ignore_materials"):
        ctx.ignore_materials = True                                # FBX 텍스처 경로가 원작자 PC(E:/MAYA/...) → 재질은 직접 만듦
    task = ac.get_instance().create_converter_task(str(src), str(dst), None, ctx)
    if not await task.wait_until_finished():
        print(f"[debris] {src.name} 변환 실패: {task.get_status()} {task.get_error_message()}")
        return False
    layer = Sdf.Layer.FindOrOpen(str(dst))                         # 이전에 열린 결과가 캐시에 남아 있으면 새로 읽음
    if layer is not None:
        layer.Reload()
    return True


# ======================= .blend → USD (Blender 헤드리스) =======================
async def _blend_to_usd(src, a, dst):
    """Blender 를 따로 띄워 물체 1개를 USD 로. Isaac 의 PYTHON*/LD_LIBRARY_PATH 가 Blender 내장 Python 을 깨지 않게 환경을 비움."""
    if not Path(BLENDER).exists():
        print(f"[debris] {src.name}: Blender 없음 ({BLENDER}) → sudo snap install blender --classic")
        return False
    ch = a.get("char", CHAR)                                       # 에셋별 탄 질감 정도 (없으면 공통 CHAR)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PYTHON", "LD_LIBRARY", "LD_PRELOAD", "CARB", "OMNI", "EXP_PATH", "ISAAC"))}
    cmd = [BLENDER, "-b", "--factory-startup", "--python", str(BLEND_SCRIPT), "--", str(src), a["object"], str(dst),
           str(OUT_DIR / "textures"), a.get("fix", "none"), str(ch["desaturate"]), str(ch["brightness"]),
           ",".join(str(v) for v in ch["tint"])]
    res = await asyncio.get_running_loop().run_in_executor(
        None, lambda: subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600))
    msg = [ln for ln in res.stdout.splitlines() if ln.startswith("[blend_export]")]
    if res.returncode != 0 or not dst.exists():
        print(f"[debris] {src.name} Blender 변환 실패 (code {res.returncode}): {(msg or res.stderr.splitlines()[-5:])}")
        return False
    print(msg[-1] if msg else f"[debris] {src.name} → {dst}")
    layer = Sdf.Layer.FindOrOpen(str(dst))
    if layer is not None:
        layer.Reload()
    return True


def _mesh_points_world(stage):
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    pts = []
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Mesh):
            v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), np.float64)
            M = np.array(cache.GetLocalToWorldTransform(p), np.float64)
            pts.append((np.c_[v, np.ones(len(v))] @ M)[:, :3])
    return np.concatenate(pts)


# ======================= 텍스처 · 재질 =======================
def _textures(name, a):
    """diffuse 는 탄 질감으로 가공(PIL 없으면 원본 + 재질에서 어둡게), normal·AO 는 복사. 반환: {종류: (상대 경로, 어둡게 배율)}."""
    tdir = OUT_DIR / "textures"
    tdir.mkdir(parents=True, exist_ok=True)
    out = {}
    for key in ("diffuse", "normal", "occlusion"):
        src = SRC_DIR / a[key]
        if not src.exists():
            print(f"[debris] {name}: {key} 텍스처 없음 {src}")
            continue
        dst = tdir / f"{name}_{key}{src.suffix.lower()}"
        scale = 1.0
        if key == "diffuse":
            try:
                from PIL import Image
                img = np.asarray(Image.open(src).convert("RGB"), np.float32) / 255.0
                gray = img @ np.array([0.299, 0.587, 0.114], np.float32)
                img = img * (1 - CHAR["desaturate"]) + gray[..., None] * CHAR["desaturate"]
                img = img * CHAR["brightness"] * np.array(CHAR["tint"], np.float32)
                dst = dst.with_suffix(".png")
                Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(dst)
            except ImportError:
                shutil.copyfile(src, dst)
                scale = CHAR["brightness"]
                print(f"[debris] {name}: PIL 없음 → 원본 색을 재질에서 {scale} 배로만 어둡게 (이끼 초록 남음)")
        else:
            shutil.copyfile(src, dst)
        out[key] = (f"./textures/{dst.name}", scale)
    return out


def _uv_name(stage):
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Mesh):
            for pv in UsdGeom.PrimvarsAPI(p).GetPrimvars():
                if pv.GetTypeName() in (Sdf.ValueTypeNames.TexCoord2fArray, Sdf.ValueTypeNames.Float2Array):
                    return pv.GetPrimvarName()
    return "st"


def _material(st, path, tex, uv):
    mat = UsdShade.Material.Define(st, path)
    sh = UsdShade.Shader.Define(st, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(ROUGHNESS)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    rd = UsdShade.Shader.Define(st, f"{path}/UV")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(uv)
    for key, (file, scale) in tex.items():
        t = UsdShade.Shader.Define(st, f"{path}/Tex_{key}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        if key == "diffuse":
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(scale, scale, scale, 1.0))
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        elif key == "normal":
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        else:
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            sh.CreateInput("occlusion", Sdf.ValueTypeNames.Float).ConnectToSource(
                t.CreateOutput("r", Sdf.ValueTypeNames.Float))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


# ======================= 정규화 래퍼 =======================
def _wrap(name, raw_path, kind, tex):
    """/Root ⊃ Norm(크기) ⊃ Yaw(긴 축 → X) ⊃ Up(Y-up → Z-up) ⊃ Center(bbox 중심 → 원점) ⊃ Model(원본 reference).
    /Root 에는 xformOp 를 두지 않음: reference 하는 쪽 prim 의 xformOp:scale 이 같은 이름이라 덮어써 정규화가 사라지기 때문."""
    raw = Usd.Stage.Open(str(raw_path))
    up = UsdGeom.GetStageUpAxis(raw)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(raw.GetPseudoRoot()).ComputeAlignedRange()
    lo, hi = np.array(box.GetMin(), float), np.array(box.GetMax(), float)
    c, ext = (lo + hi) / 2, hi - lo
    ez = ext[[0, 2, 1]] if up == UsdGeom.Tokens.y else ext.copy()  # rotateX(90): (x, y, z) → (x, −z, y)
    yaw = 0.0
    if kind == "log" and ez[1] > ez[0]:
        yaw, ez = 90.0, ez[[1, 0, 2]]
    s = (1.0 / ez[0], 2.0 / ez[1], 2.0 / ez[2]) if kind == "log" else tuple(2.0 / ez)
    if kind == "stump":                                            # 줄기 기준: 위쪽 40% 정점의 중심·반지름 → 반지름 1, 높이 1, 밑면 z=0
        if up != UsdGeom.Tokens.z:
            raise RuntimeError(f"{name}: 그루터기는 Z-up 원본만 지원")
        P = _mesh_points_world(raw)
        z0, z1 = P[:, 2].min(), P[:, 2].max()
        band = P[P[:, 2] > z0 + 0.6 * (z1 - z0)]
        cx, cy = (band[:, 0].min() + band[:, 0].max()) / 2, (band[:, 1].min() + band[:, 1].max()) / 2
        r_trunk = float(np.median(np.hypot(band[:, 0] - cx, band[:, 1] - cy)))
        c = np.array([cx, cy, z0])
        s = (1.0 / r_trunk, 1.0 / r_trunk, 1.0 / (z1 - z0))
    target = raw.GetDefaultPrim()
    if not target:
        target = next(iter(raw.GetPseudoRoot().GetChildren()))

    st = _new_stage(OUT_DIR / f"{name}.usd")
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Root")
    st.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(st, "/Root/Norm").AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in s]))
    UsdGeom.Xform.Define(st, "/Root/Norm/Yaw").AddRotateZOp().Set(yaw)
    upx = UsdGeom.Xform.Define(st, "/Root/Norm/Yaw/Up")
    upx.AddRotateXOp().Set(90.0 if up == UsdGeom.Tokens.y else 0.0)
    UsdGeom.Xform.Define(st, "/Root/Norm/Yaw/Up/Center").AddTranslateOp().Set(Gf.Vec3d(*(-c).tolist()))
    model = st.DefinePrim("/Root/Norm/Yaw/Up/Center/Model")
    model.GetReferences().AddReference(f"./{raw_path.name}", target.GetPath())
    if tex:                                                        # .blend 는 Blender 가 만든 재질을 그대로 씀
        mat = _material(st, "/Root/Looks/Char", tex, _uv_name(raw))
        UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    st.GetRootLayer().Save()
    mpu = UsdGeom.GetStageMetersPerUnit(raw)
    extra = {"trunk_r_ratio": round(float(r_trunk / (max(ext[0], ext[1]) / 2)), 2)} if kind == "stump" else {}
    return {**extra, "size_m": [round(float(v) * mpu, 3) for v in ext], "up": up, "yaw": yaw, "uv": _uv_name(raw),
            "meshes": sum(1 for p in raw.Traverse() if p.IsA(UsdGeom.Mesh))}


async def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, a in ASSETS.items():
        if a["kind"] == "texture":
            (OUT_DIR / "textures").mkdir(parents=True, exist_ok=True)
            miss = [f for f in a["maps"].values() if not (SRC_DIR / f).exists()]
            if miss:
                print(f"[debris] {name}: 원본 없음 {miss} → 건너뜀")
                continue
            for key, f in a["maps"].items():
                shutil.copyfile(SRC_DIR / f, OUT_DIR / "textures" / f"{name}_{key}.png")
            print(f"[debris] {name} 텍스처 {len(a['maps'])}장 → {OUT_DIR / 'textures'}")
            continue
        src = SRC_DIR / a["src"]
        if not src.exists():
            print(f"[debris] {name}: 원본 없음 {src} → 건너뜀")
            continue
        raw = OUT_DIR / f"{name}_raw.usd"
        suffix = src.suffix.lower()
        if suffix == ".dae":
            ok = _dae_to_usd(src, raw)
        elif suffix == ".blend":
            ok = await _blend_to_usd(src, a, raw)
        else:
            ok = await _fbx_to_usd(src, raw)
        if not ok:
            continue
        info = _wrap(name, raw, a["kind"], _textures(name, a) if "diffuse" in a else {})
        print(f"[debris] {name} → {OUT_DIR / (name + '.usd')}  원본 크기(m) {info['size_m']} up={info['up']} "
              f"메시 {info['meshes']} UV={info['uv']} 축회전 {info['yaw']}°")


if "omni.kit.app" in sys.modules:                                   # Isaac Script Editor: Kit 이벤트 루프가 이미 돌고 있음
    asyncio.ensure_future(main())
else:                                                              # Isaac 밖 (FBX 는 Blender 로 변환)
    asyncio.run(main())
