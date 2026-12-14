"""Spot 단일 영상의 장애물 접근과 첫 접촉 링크 및 PhysX 접촉 상대를 대조한다.
PostFire 충돌 메시의 연결 성분과 world_gt.json으로 충돌면을 식별한다.
접촉 진단 시 발을 포함한 링크의 월드 자세와 센서 접촉력을 별도 저장한다.
접촉점·면 번호가 맞지 않거나 보고가 누락되면 상대를 미확인으로 남긴다.
"""

import json
import math
import re
from pathlib import Path

import numpy as np


def approach_cases(points, world, requested=()):
    """기본은 최단 거리 스폰이다. 물체를 비껴간 경우 _P번호로 다른 스폰을 지정할 수 있다."""
    selected = set(requested)
    for group in ("rocks", "logs", "stumps"):
        for obj in world[group]:
            name = obj["id"]
            if not re.fullmatch(r"(Rock|Log|Stump)_[0-9]+", name):
                raise ValueError(f"장애물 식별자 확인 필요: {name}")
            x, y = obj["x"], obj["y"]
            nearest = min(range(len(points)), key=lambda i: math.hypot(points[i]["x"] - x, points[i]["y"] - y))
            starts = [(name, nearest)]
            starts.extend((f"{name}_P{i:03d}", i) for i in range(len(points)) if f"target:{name}_P{i:03d}" in selected)
            for trial, i in starts:
                p = points[i]
                yield dict(band="target", trial=trial, spawn=i, x=p["x"], y=p["y"], slope=p["max_slope_deg"],
                           yaw=math.atan2(y - p["y"], x - p["x"]), vx=.30, vy=0., wz=0.,
                           command="approach", target_id=name, target_x=x, target_y=y)


def select_cases(cases, requested):
    by_id = {f"{c['band']}:{c['trial']}": c for c in cases}
    missing = set(requested) - by_id.keys()
    if missing or len(set(requested)) != len(requested):
        raise ValueError(f"시험 번호 또는 장애물 이름을 중복 없이 선택하세요. 없는 항목 {sorted(missing)}")
    return [by_id[key] for key in requested]


class ContactTrace:
    """첫 물리 스텝부터 자동 리셋 직전까지 자세와 접촉력 이력의 최대 크기를 기록한다."""

    def __init__(self, base):
        self.robot = base.scene["robot"]
        self.sensor = base.scene.sensors["contact_forces"]
        self.dt = base.step_dt
        self.poses = []
        self.forces = []

    def sample(self):
        # 시뮬레이터 텐서는 다음 스텝에서 갱신된다. 링크와 센서의 인덱스 순서는 다를 수 있다.
        self.poses.append(self.robot.data.body_link_pose_w[0].clone())
        self.forces.append(self.sensor.data.net_forces_w_history[0].norm(dim=-1).amax(dim=0))

    def save(self, path):
        import torch

        np.savez_compressed(path, time_s=np.arange(1, len(self.poses) + 1) * self.dt,
                            links=self.robot.body_names, pose_xyz_wxyz=torch.stack(self.poses).cpu().numpy(),
                            sensors=self.sensor.body_names, peak_force_n=torch.stack(self.forces).cpu().numpy())


class CollisionSurface:
    """정적 월드의 실제 삼각형 순서를 유지한다. 좌표 단위는 m다."""

    def __init__(self, vertices, faces, objects, terrain):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        edges = (faces.ravel(), np.roll(faces, -1, axis=1).ravel())
        graph = coo_matrix((np.ones(faces.size), edges), shape=(len(vertices),) * 2)
        count, component = connected_components(graph, directed=False)
        if count != len(objects) + int(terrain):
            raise ValueError("PostFire 충돌 메시와 물체 개수가 다릅니다.")
        names = {}
        if terrain:
            names[int(np.bincount(component).argmax())] = "terrain"
        for i in range(count):
            if i in names:
                continue
            xy = vertices[component == i, :2].mean(axis=0)
            matches = [o["id"] for o in objects if np.linalg.norm(xy - [o["x"], o["y"]]) <= 0.20]
            if len(matches) != 1 or matches[0] in names.values():
                raise ValueError(f"충돌체와 world_gt.json 위치를 대조할 수 없습니다. {xy}")
            names[i] = matches[0]
        self.triangles = vertices[faces]
        self.labels = np.array([names[i] for i in range(count)])[component[faces[:, 0]]]
        self.minimum = self.triangles.min(axis=1)
        self.maximum = self.triangles.max(axis=1)

    def nearby(self, point):
        """면 번호를 확인하지 못한 경우에만 공간 후보를 별도로 남긴다."""
        from trimesh.triangles import closest_point

        mask = ((self.minimum - 0.03 <= point) & (point <= self.maximum + 0.03)).all(axis=1)
        if not mask.any():
            return []
        closest = closest_point(self.triangles[mask], np.tile(point, (int(mask.sum()), 1)))
        selected = np.linalg.norm(closest - point, axis=1) <= 0.03
        return np.unique(self.labels[mask][selected]).tolist()

    def identify(self, index, point):
        from trimesh.triangles import closest_point

        if not 0 <= index < len(self.labels):
            return "unknown", None
        nearest = closest_point(self.triangles[index:index + 1], np.asarray([point], dtype=float))[0]
        distance = float(np.linalg.norm(nearest - point))
        if not np.isfinite(distance):
            return "unknown", None
        return (str(self.labels[index]) if distance <= 0.03 else "unknown"), distance


def load_surfaces(world_dir):
    from pxr import Usd, UsdGeom

    root = Path(world_dir)
    world = json.loads((root / "world_gt.json").read_text())
    meta = json.loads((root / "terrain_meta.json").read_text())
    surfaces = {}
    for key, groups in (("collision_mesh", ("rocks", "logs", "stumps")), ("litter_collision", ("litter",))):
        info = meta[key]
        stage = Usd.Stage.Open(str(root / info["file"]))
        mesh = UsdGeom.Mesh.Get(stage, info["prim_path"])
        vertices = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        objects = [obj for group in groups for obj in world[group]]
        surfaces[mesh.GetPrim().GetName()] = CollisionSurface(vertices, faces, objects, key == "collision_mesh")
    return surfaces


class ContactReplay:
    def __init__(self, base, surfaces):
        self.base = base
        self.surfaces = surfaces
        self.points = []
        self.headers = 0
        self.start = base._sim_step_counter

    def on_contact(self, headers, data):
        from pxr import PhysicsSchemaTools

        def path(value):
            return str(PhysicsSchemaTools.intToSdfPath(value))

        tick = self.base._sim_step_counter - self.start
        for header in headers:
            if not header.num_contact_data:
                continue
            self.headers += 1
            for side in (0, 1):
                actor = path(getattr(header, f"actor{side}"))
                link = actor.rsplit("/", 1)[-1]
                if link != "body" and not link.endswith(("_uleg", "_lleg")):
                    continue
                other = path(getattr(header, f"collider{1 - side}"))
                offset = header.contact_data_offset
                for i in range(offset, offset + header.num_contact_data):
                    contact = data[i]
                    self.points.append(dict(tick=tick, link=link, collider=other,
                                            face=int(getattr(contact, f"face_index{1 - side}")),
                                            point=[float(x) for x in contact.position]))

    def matches(self, link, step):
        end = step * self.base.cfg.decimation
        history = self.base.scene.sensors["contact_forces"].cfg.history_length
        hits = []
        for event in self.points:
            if event["link"] != link or not end - history < event["tick"] <= end:
                continue
            mesh = self.surfaces.get(event["collider"].rsplit("/", 1)[-1])
            label, distance = mesh.identify(event["face"], event["point"]) if mesh else ("unknown", None)
            nearby = mesh.nearby(event["point"]) if mesh and label == "unknown" else []
            hits.append(dict(event, surface=label, face_distance_m=distance, nearby=nearby))
        return hits

    def report(self, case, result, meter):
        dt = self.base.step_dt
        trial = dict(case, step=0, seconds=meter.count * dt, reason=result["end"])
        rows = meter.records([trial], dt)
        first = rows[0]["first_s"]
        links = []
        for row in rows:
            if not row["link"]:
                continue
            step = round(row["first_link_s"] / dt)
            points = self.matches(row["link"], step)
            labels = sorted({p["surface"] for p in points}) or ["unknown"]
            links.append(dict(link=row["link"], first=row["first_link_s"] == first,
                              first_s=row["first_link_s"], surfaces=labels, points=points,
                              tilt_deg=float(meter.tilts[step - 1, 0]),
                              first_force_n=float(meter.forces[step - 1, 0, meter.names.index(row["link"])]),
                              peak_force_n=row["max_force_n"], longest_contact_s=row["longest_contact_s"]))
        outcome = rows[0]["outcome"]
        return dict(end=outcome, first_s=first, observed_s=rows[0]["observed_s"], recovered=rows[0]["recovered"],
                    physx_headers=self.headers, links=links)
