"""소화 킷 USD와 킷을 단 Spot USD를 생성한다. 치수를 바꾼 뒤 다시 실행하면 모두 갱신된다.

입력: ../spot_stowed_rake_lower.usda (수정하지 않음). 부착과 호스 계산은 suppression_rig.py를 쓴다.
출력: suppression_kit.usda, ../spot_stowed_rake_lower_suppression.usda, ../spot_suppression_motion_demo.usd
실행: usd-core가 있는 파이썬 또는 Isaac Sim의 python.sh 로 이 파일을 실행한다.
"""
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from suppression_rig import CLAMPS, DECK_Z, HoseRig, Hose, attach, find_links, tube, tube_faces

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "spot_stowed_rake_lower.usda"
ROBOT = HERE.parent / "spot_stowed_rake_lower_suppression.usda"
DEMO = HERE.parent / "spot_suppression_motion_demo.usd"
KIT = HERE / "suppression_kit.usda"

TANK_R, TANK_X, DOME = 0.065, (-0.395, -0.125), 0.045
TANK_Z = DECK_Z + 0.018 + TANK_R
NOZZLE_Z = 0.066
# (색, 거칠기, 금속성)
LOOKS = {"red": ((.78, .06, .05), .35, 0), "dark": ((.09, .10, .11), .6, 0), "steel": ((.62, .64, .67), .3, 1),
         "rubber": ((.03, .03, .035), .85, 0), "white": ((.93, .93, .92), .5, 0)}
# 질량 (kg, 중심, 크기 m, 부착 링크). 합계 3.0 kg
MASSES = ((2.0, (-.26, 0, TANK_Z), (.25, .115, .115), "body"),            # 소화약제 2 L
          (0.45, (-.26, 0, TANK_Z), (.27, .13, .13), "body"),             # 빈 탱크
          (0.20, (-.26, 0, DECK_Z), (.25, .17, .03), "body"),             # 받침
          (0.20, (-.19, .098, DECK_Z + .03), (.085, .048, .044), "body"), # 펌프
          (0.15, (.16, 0, .062), (.18, .05, .04), "arm0_link_wr1"))       # 노즐


def box(c, s):
    p = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s + c
    return p, np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])


def revolve(profile, c, axis="X", n=48):
    """(축 위치, 반지름) 윤곽을 축 둘레로 돌린다."""
    a = np.arange(n) * 2 * np.pi / n
    p = np.array([[x, r * math.cos(t), r * math.sin(t)] for x, r in profile for t in a])
    if axis == "Z":
        p = p[:, [1, 2, 0]]
    return p + c, tube_faces(len(profile), n)


def pipe(points, radius):
    t = np.linspace(0, 1, 25)[:, None]
    a, b, c = np.array(points, float)
    return tube((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t ** 2 * c, 16, radius)[0], tube_faces(25, 16)


def normals(p, f, angle=40):
    """면 사이 각이 angle보다 작을 때만 부드럽게 잇는 faceVarying 법선."""
    fn = np.cross(p[f[:, 2]] - p[f[:, 0]], p[f[:, 3]] - p[f[:, 1]])
    unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    share = [[] for _ in p]
    for i, q in enumerate(f):
        for v in q:
            share[v].append(i)
    out = []
    for i, q in enumerate(f):
        for v in q:
            near = [j for j in share[v] if unit[j] @ unit[i] > math.cos(math.radians(angle))] or [i]
            m = fn[near].sum(0)
            out.append(m / max(np.linalg.norm(m), 1e-12))
    return np.array(out)


def look(stage, part, name):
    path = f"{part}/Looks/{name}"
    if not stage.GetPrimAtPath(path):
        UsdGeom.Scope.Define(stage, f"{part}/Looks")
        color, rough, metal = LOOKS[name]
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        mat = UsdShade.Material.Define(stage, path)
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return UsdShade.Material(stage.GetPrimAtPath(path))


def add(stage, part, name, geo, color, nrm=None):
    p, f = geo
    m = UsdGeom.Mesh.Define(stage, f"{part}/{name}")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray(len(f), 4))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.astype(np.int32).ravel()))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((normals(p, f) if nrm is None else nrm).astype(np.float32)))
    m.SetNormalsInterpolation("faceVarying" if nrm is None else "vertex")
    m.CreateDisplayColorAttr([Gf.Vec3f(*LOOKS[color][0])])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(look(stage, part, color))
    return m


def collider(stage, path, kind, center, **attrs):
    g = getattr(UsdGeom, kind).Define(stage, path)
    for k, v in attrs.items():
        g.GetPrim().GetAttribute(k).Set(v)
    g.AddTranslateOp().Set(Gf.Vec3d(*center))
    g.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    return g


def ring(center):
    return revolve([(-.006, .0062), (-.006, .0105), (.006, .0105), (.006, .0062)], center, n=24)


def build_kit():
    stage = Usd.Stage.CreateNew(str(KIT)) if not KIT.exists() else Usd.Stage.Open(str(KIT))
    stage.GetRootLayer().Clear()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = "/suppression_kit"
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    for part in ("deck", "clamp_sh1", "clamp_el0", "nozzle", "hose"):
        UsdGeom.Xform.Define(stage, f"{root}/{part}")

    d, c = root + "/deck", (0, 0, TANK_Z)
    t = np.linspace(0.02, np.pi / 2, 14)
    shell = [(TANK_X[0] + DOME * (1 - math.cos(a)), TANK_R * math.sin(a)) for a in t]
    shell += [(TANK_X[1] - DOME * (1 - math.cos(a)), TANK_R * math.sin(a)) for a in t[::-1]]
    add(stage, d, "tank", revolve(shell, c, n=64), "red")
    add(stage, d, "label", revolve([(-.285, TANK_R + .0006), (-.235, TANK_R + .0006)], c, n=64), "white")
    add(stage, d, "plate", box((-.26, 0, DECK_Z + .004), (.25, .17, .008)), "dark")
    for i, y in enumerate((-.066, .066)):
        add(stage, d, f"rail{i}", box((-.26, y, .0845), (.25, .022, .021)), "dark")
    for i, x in enumerate((-.335, -.185)):
        add(stage, d, f"saddle{i}", box((x, 0, DECK_Z + .018), (.026, .12, .028)), "dark")
        add(stage, d, f"strap{i}", revolve([(x - .01, TANK_R + .0005), (x - .01, TANK_R + .003),
                                           (x + .01, TANK_R + .003), (x + .01, TANK_R + .0005)], c, n=64), "steel")
    add(stage, d, "fill_cap", revolve([(-.008, .017), (.018, .017), (.018, .0001)], (-.352, 0, TANK_Z + TANK_R), "Z"), "dark")
    add(stage, d, "pump", box((-.19, .098, DECK_Z + .030), (.085, .048, .044)), "dark")
    add(stage, d, "outlet", pipe([(-.285, .045, TANK_Z - .035), (-.27, .098, DECK_Z + .03), (-.230, .098, DECK_Z + .03)], .006), "steel")
    g = CLAMPS[1][1]
    add(stage, d, "hose_guide", ring(g), "steel")
    add(stage, d, "hose_guide_post", box((g[0], .110, DECK_Z + .002), (.012, .032, .024)), "dark")
    collider(stage, d + "/tank_collider", "Capsule", (sum(TANK_X) / 2, 0, TANK_Z), axis="X", radius=TANK_R,
             height=TANK_X[1] - TANK_X[0] - 2 * TANK_R)
    collider(stage, d + "/pump_collider", "Cube", (-.19, .098, DECK_Z + .030), size=1.0).AddScaleOp().Set(Gf.Vec3f(.085, .048, .044))

    for part, marks in (("clamp_sh1", CLAMPS[2:3]), ("clamp_el0", CLAMPS[3:5])):
        for i, (_, (x, y, z), _) in enumerate(marks):
            add(stage, f"{root}/{part}", f"ring{i}", ring((x, y, z)), "steel")
            add(stage, f"{root}/{part}", f"arm{i}", box((x, (y - .009 + .034) / 2, z), (.012, y - .009 - .034, .010)), "dark")

    n, c = root + "/nozzle", (0, 0, NOZZLE_Z)
    add(stage, n, "clamp", box((.103, 0, .046), (.034, .050, .022)), "dark")
    add(stage, n, "barrel", revolve([(.085, .0001), (.085, .012), (.20, .012), (.20, .016), (.232, .016), (.256, .009),
                                     (.262, .009), (.262, .005), (.245, .005), (.245, .0001)], c), "steel")
    add(stage, n, "ring", revolve([(.202, .0165), (.202, .0185), (.214, .0185), (.214, .0165)], c), "red")
    inlet = CLAMPS[5][1]
    add(stage, n, "inlet", pipe([np.array(inlet) - (.004, 0, 0), (.122, inlet[1], inlet[2]), (.122, .006, NOZZLE_Z)], .0075), "steel")
    tip = UsdGeom.Xform.Define(stage, n + "/spray_tip")
    tip.AddTranslateOp().Set(Gf.Vec3d(.262, 0, NOZZLE_Z))
    tip.GetPrim().SetDocumentation("분사 원점. +X가 분사 방향.")
    collider(stage, n + "/nozzle_collider", "Cylinder", (.1735, 0, NOZZLE_Z), axis="X", radius=.0185, height=.177)

    rings = Hose().n
    add(stage, root + "/hose", "tube", (np.zeros((rings * 12, 3)), tube_faces(rings)), "rubber", np.zeros((rings * 12, 3)))
    stage.GetRootLayer().Save()


def add_mass(stage, body_path):
    """킷을 포함한 무게중심·관성을 넣고, 질량 값은 원본 그대로 둔다.

    킷 3 kg은 spot_rl_policy.py의 DEPLOY_PAYLOAD_KG(3.0)가 실행 때 더하므로 여기서 더하면 두 번 들어간다.
    """
    body = stage.GetPrimAtPath(body_path)
    api, frames = UsdPhysics.MassAPI(body), HoseRig(stage, body_path).frames()
    q = np.array(Gf.Matrix3d(Gf.Quatd(api.GetPrincipalAxesAttr().Get()))).T
    parts = [(api.GetMassAttr().Get(), np.array(api.GetCenterOfMassAttr().Get()),
              q @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ q.T)]
    for m, c, size, link in MASSES:
        s, f = np.array(size), frames[link]
        r = f[:3, :3]
        parts.append((m, r @ np.array(c) + f[:3, 3], r @ (np.diag(s @ s - s ** 2) * m / 12) @ r.T))
    total = sum(p[0] for p in parts)
    com = sum(m * c for m, c, _ in parts) / total
    inertia = sum(i + m * (((c - com) @ (c - com)) * np.eye(3) - np.outer(c - com, c - com)) for m, c, i in parts)
    diag, axes = np.linalg.eigh(inertia)
    axes[:, 2] *= np.sign(np.linalg.det(axes))
    body.SetDocumentation('질량에는 소화 킷 3 kg이 빠져 있다. DEPLOY_PAYLOAD_KG=3.0이 실행 때 더한다. 무게중심·관성은 킷 포함 값.')
    api.GetCenterOfMassAttr().Set(Gf.Vec3f(*com))
    api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*diag))
    api.GetPrincipalAxesAttr().Set(Gf.Quatf(Gf.Matrix3d(axes.T.tolist()).ExtractRotation().GetQuat()))
    print(f"USD 질량 {parts[0][0]:.3f} kg (실행 시 킷 포함 {total:.3f} kg), 무게중심 {parts[0][1].round(4)} -> {com.round(4)}")


def new_stage(path, reference):
    layer = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else Sdf.Layer.CreateNew(str(path))
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = stage.OverridePrim("/spot")
    root.GetReferences().AddReference(reference, "/spot")
    stage.SetDefaultPrim(root)
    return stage


def build_robot():
    stage = new_stage(ROBOT, "./" + BASE.name)
    rig = attach(stage, "/spot/body", "./suppression/" + KIT.name)
    rig.update(1 / 60)
    add_mass(stage, "/spot/body")
    stage.GetRootLayer().Save()


# 동작 확인용: (시각 s, sh1, el0, wr0 도)
KEYS = ((0, -160, 167, -7), (1, -160, 167, -7), (3, 9.7, 63.2, -35.6), (4.5, 9.7, 63.2, -35.6),
        (6.5, -107.7, 138.8, 15.9), (8.5, -107.7, 138.8, 15.9), (10.5, -160, 167, -7), (11.5, -160, 167, -7))


def rot(axis, deg):
    return np.array(Gf.Matrix3d(Gf.Rotation(Gf.Vec3d.Axis("XYZ".index(axis)), deg))).T


def move(p=(0, 0, 0), r=None):
    m = np.eye(4)
    m[:3, 3] = p
    if r is not None:
        m[:3, :3] = r
    return m


def build_demo(fps=24):
    """물리를 끄고 팔 자세와 호스를 시간 샘플로 저장한다. 재생만 하면 호스가 휘는 모습이 보인다."""
    stage = new_stage(DEMO, "./" + ROBOT.name)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(KEYS[-1][0] * fps)
    for p in list(stage.Traverse()):
        if p.IsA(UsdPhysics.Joint):
            p.SetActive(False)
        elif p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
    spec = stage.GetRootLayer().GetPrimAtPath("/spot")
    spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(deletedItems=["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]))
    for leg, sx, sy in (("fl", 1, 1), ("fr", 1, -1), ("hl", -1, 1), ("hr", -1, -1)):      # 서 있는 다리 자세
        m = move((sx * .29785, sy * .055, 0))
        for part, offset, deg in (("hip", (0, 0, 0), 0), ("uleg", (0, sy * .110945, 0), math.degrees(.9 if sx > 0 else 1.1)),
                                  ("lleg", (.025, 0, -.3205), math.degrees(-1.5)), ("foot", (0, 0, -.3365), 0)):
            m = m @ move(offset, rot("Y", deg))
            x = UsdGeom.Xformable(stage.GetPrimAtPath(f"/spot/{leg}_{part}"))
            x.ClearXformOpOrder()
            x.AddTransformOp(opSuffix="stand").Set(Gf.Matrix4d(m.T.tolist()))
    rig = HoseRig(stage, "/spot/body")
    links = find_links(stage, "/spot/body")
    ops = {n: UsdGeom.Xformable(p).GetOrderedXformOps()[0] for n, p in links.items() if n != "body"}
    t, key = [k[0] for k in KEYS], np.array(KEYS)[:, 1:]
    for frame in range(int(KEYS[-1][0] * fps) + 1):
        s = frame / fps
        i = min(max(np.searchsorted(t, s, side="right") - 1, 0), len(t) - 2)
        u = min((s - t[i]) / (t[i + 1] - t[i]), 1)
        sh1, el0, wr0 = key[i] + (key[i + 1] - key[i]) * (u * u * (3 - 2 * u))
        m = move()
        for name, offset, axis, deg in (("sh0", (.292, 0, .188), "Z", 0), ("sh1", (0, 0, 0), "Y", sh1),
                                        ("el0", (.3385, 0, 0), "Y", el0), ("el1", (.4033, 0, .075), "X", 0),
                                        ("wr0", (0, 0, 0), "Y", wr0), ("wr1", (0, 0, 0), "X", 0),
                                        ("fngr", (.11745, 0, .01482), "Y", 0)):
            m = m @ move(offset, rot(axis, deg))
            ops["arm0_link_" + name].Set(Gf.Matrix4d(m.T.tolist()), frame)
        rig.update(1 / fps, Usd.TimeCode(frame))
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    build_kit()
    build_robot()
    build_demo()
    print("생성 완료:", KIT, ROBOT, DEMO, sep="\n  ")
