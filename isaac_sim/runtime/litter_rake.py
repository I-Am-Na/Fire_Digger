"""Smooth 낙엽을 더미당 500장으로 줄이고 열화상 설정의 기준 온도 라벨을 추가한다.
굴착 브리지의 HOLD 중 이동한 갈퀴 네 끝의 궤적만 잎과 시각용 둔덕에 반영한다.
보행 충돌 메시와 원본 USD를 보존하고, 덮개가 걷힌 잔불의 클래스를 세션에서 전환한다.
"""
import json

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdSemantics, UsdShade, Vt

ROOT = "/World/PostFireWorld"
SWATH = .085  # 갈퀴 끝 하나가 끌어오는 잎의 중심까지 거리(m)
MAX_DEPTH = .055


def label_temperatures(stage, folder, *, persist=False):
    """맵 생성 시에는 출력 레이어에, 실행 시에는 세션에만 기준 온도를 기록한다."""
    import yaml
    cfg = yaml.safe_load((folder / "vision_smooth.yaml").read_text())["thermal_sim_node"]["ros__parameters"]
    delta = dict(item.split(":") for item in cfg["fixed_deltas"])
    delta["rock"] = cfg["rock_day_delta_k" if cfg["time_of_day"] == "day" else "rock_night_delta_k"]
    layer = stage.GetRootLayer() if persist else stage.GetSessionLayer()
    with Usd.EditContext(stage, layer):
        root = stage.GetPrimAtPath(ROOT)
        objects = [root.GetChild("Terrain")]
        for group in ("Rocks", "Logs", "Stumps", "Litter"):
            objects.extend(root.GetChild(group).GetChildren())
        for prim in objects:
            name = prim.GetAttribute("semantics:labels:class").Get()[0]
            celsius = float(cfg["ambient_c"]) + float(delta.get(name, 0))
            UsdSemantics.LabelsAPI.Apply(prim, "temperature").CreateLabelsAttr().Set([f"{celsius:g}"])


def write_points(mesh, xyz):
    xyz = np.ascontiguousarray(xyz.reshape(-1, 3), dtype=np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
    bounds = np.stack((xyz.min(0), xyz.max(0)))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))


def thin_leaves(stage):
    """각 더미를 각도·거리별로 나눠 원래 잎과 UV를 한 쌍씩 선택한다."""
    count = 500
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for pile in stage.GetPrimAtPath(ROOT + "/Litter").GetChildren():
            mesh = UsdGeom.Mesh(pile.GetChild("Leaves"))
            faces = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            if len(faces) <= count:
                continue
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            if (not np.all(faces == 4) or not np.array_equal(indices, np.arange(4 * len(faces)))
                    or uv.IsIndexed() or uv.GetInterpolation() != "vertex"):
                raise ValueError(f"{pile.GetName()} 낙엽 메시 또는 UV 형식 불일치")
            leaves = np.asarray(mesh.GetPointsAttr().Get()).reshape(-1, 4, 3)
            atlas = np.asarray(uv.Get()).reshape(-1, 4, 2)
            centers = leaves.mean(axis=1)
            center = np.array(pile.GetChild("Base").GetAttribute("points").Get()[0])
            xy = centers[:, :2] - center[:2]
            angle = np.arctan2(xy[:, 1], xy[:, 0])
            radius = np.linalg.norm(xy, axis=1)
            # 같은 장면을 다시 열어도 같은 잎을 남긴다. 각 구간 안에서만 무작위 선택한다.
            rng = np.random.default_rng(116)
            chosen = []
            for sector in np.array_split(angle.argsort(), 25):
                ordered = sector[radius[sector].argsort()]
                chosen.extend(rng.choice(group) for group in np.array_split(ordered, count // 25))
            # 원래 사각형 총면적을 유지하고 각 잎의 중심, 방향, 텍스처를 보존한다.
            def area(quads):
                return np.linalg.norm(np.cross(quads[:, 1] - quads[:, 0],
                                               quads[:, 3] - quads[:, 0]), axis=1).sum()

            selected = leaves[chosen]
            scale = np.sqrt(area(leaves) / area(selected))
            pivot = centers[chosen, None, :]
            points = pivot + (selected - pivot) * scale
            st = Vt.Vec2fArray.FromNumpy(atlas[chosen].reshape(-1, 2))
            with Sdf.ChangeBlock():
                write_points(mesh, points)
                mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(count, 4, np.int32)))
                mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.arange(4 * count, dtype=np.int32)))
                uv.Set(st)
            print(f"[litter] {pile.GetName()} {len(faces)}장 → {count}장 · 크기 {scale:.2f}배")


class Pile:
    def __init__(self, stage, entry, spec, ground):
        self.ground = ground
        self.ember = stage.GetPrimAtPath(entry["prim_path"])
        self.cover = entry["cover_cm"] / 100.
        self.exposed = False
        self.height = spec["height_m"]
        self.fluff = spec["fluff_m"]
        path = ROOT + "/Litter/" + entry["pile"]
        self.leaves = UsdGeom.Mesh.Get(stage, path + "/Leaves")
        self.quads = np.array(self.leaves.GetPointsAttr().Get()).reshape(-1, 4, 3)
        base = UsdGeom.Mesh.Get(stage, path + "/Base")
        self.vertices = np.array(base.GetPointsAttr().Get())
        self.center = self.vertices[0, :2].copy()
        self.radius = np.linalg.norm(self.vertices[:, :2] - self.center, axis=1).max()
        self.depth = np.zeros(len(self.vertices))
        # 기존 충돌면의 형상과 물리 재질은 유지한다. 표시용 복사본만 변형한다.
        self.skin = UsdGeom.Mesh.Define(stage, path + "/SweptCover")
        for key in ("faceVertexCounts", "faceVertexIndices", "subdivisionScheme"):
            self.skin.GetPrim().GetAttribute(key).Set(base.GetPrim().GetAttribute(key).Get())
        material = UsdShade.MaterialBindingAPI(base).ComputeBoundMaterial()[0]
        if material:
            UsdShade.MaterialBindingAPI.Apply(self.skin.GetPrim()).Bind(material)
        write_points(self.skin, self.vertices)
        base.MakeInvisible()

    def mound(self, xy):
        r2 = np.sum((xy - self.center)**2, axis=-1) / self.radius**2
        return np.array([self.ground(x, y) for x, y in xy]) + .004 + self.height * np.maximum(0., 1. - r2)

    def sweep(self, start, end):
        if np.min(np.linalg.norm(end[:, :2] - self.center, axis=1)) > self.radius + .7:
            return
        mid = (start + end) * .5
        top = self.mound(mid[:, :2])
        valid = (mid[:, 2] <= top + self.fluff) & (mid[:, 2] >= top - self.height - .01)
        move = end[:, :2] - start[:, :2]
        valid &= np.linalg.norm(move, axis=1) > .001
        if not valid.any():
            return
        origin, step = start[valid, :2], move[valid]
        length = np.linalg.norm(step, axis=1)

        def nearest(xy):
            rel = xy[:, None, :] - origin
            t = np.clip((rel * step).sum(axis=2) / length**2, 0., 1.)
            dist = np.linalg.norm(rel - step * t[:, :, None], axis=2)
            return dist.min(axis=1), dist.argmin(axis=1)

        centers = self.quads.mean(axis=1)
        dist, tooth = nearest(centers[:, :2])
        hit = dist < SWATH
        if hit.any():
            before = centers[hit, :2]
            shift = step[tooth[hit]]
            self.quads[hit, :, :2] += shift[:, None, :]
            self.quads[hit, :, 2] += (self.mound(before + shift) - self.mound(before))[:, None]
            write_points(self.leaves, self.quads)

        dist, tooth = nearest(self.vertices[:, :2])
        cut = .35 * length[tooth] * np.clip((.16 - dist) / .09, 0., 1.)
        depth = np.minimum(self.depth + cut, MAX_DEPTH)
        if not np.array_equal(depth, self.depth):
            self.depth = depth
            skin = self.vertices.copy()
            skin[:, 2] -= depth
            write_points(self.skin, skin)
        if not self.exposed and self.depth[0] >= self.cover:
            remaining = np.linalg.norm(self.quads[:, :, :2].mean(axis=1) - self.center, axis=1)
            if remaining.min() > .065:
                self.ember.GetAttribute("semantics:labels:class").Set(["exposed_ember"])
                self.exposed = True
                print(f"[litter] {self.ember.GetName()} 잔불 노출", flush=True)


class LitterRake:
    def __init__(self, stage, folder, ground):
        self.stage = stage
        self.previous = None
        entries = json.loads((folder / "embers_gt.json").read_text())["embers"]
        piles = json.loads((folder.parent / "world_gt.json").read_text())["litter"]
        entries = [e for e in entries if e["label"] == "buried_ember_zone"]
        specs = {p["id"]: p for p in piles}
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            self.piles = [Pile(stage, e, specs[e["pile"]], ground) for e in entries]

    def reset_path(self):
        self.previous = None

    def update(self, tips):
        end = np.asarray(tips, dtype=float)
        start = self.previous
        if start is not None:
            travel = np.linalg.norm(end[:, :2] - start[:, :2], axis=1).max()
            if travel < .01 and np.max(np.abs(end[:, 2] - start[:, 2])) < .01:
                return
            # 초기 자세 전환이나 순간이동을 긴 쓸기 동작으로 처리하지 않는다.
            if .01 <= travel <= .25 and np.max(np.abs(end[:, 2] - start[:, 2])) <= .15:
                with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                    for pile in self.piles:
                        pile.sweep(start, end)
        self.previous = end.copy()
