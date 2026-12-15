"""Blind Rough 6단계 훈련에 필요한 경사면 네 장과 장애물 지형 한 장을 만든다.
동일한 격자에서 USD 충돌 삼각형과 보상용 높이맵을 생성한다.
PostFire 정밀 맵은 6단계에서 읽기 전용으로 사용한다.
"""
import json
from pathlib import Path

import numpy as np

STAGES = (300, 400, 500, 500, 500, 800)
NAMES = ("0~5°", "5~10°", "10~15°", "15~20°", "돌·요철·낮은 통나무", "PostFire 정밀 맵")
SHARED = Path.home() / "Documents/Fire_Digger_공유"
POSTFIRE = SHARED / "Spot_STEP2/postfire_world_refined"
INITIAL = (Path.home() / "fire_digger_rl_logs/rsl_rl/spot_postfire" /
           "2026-12-14_17-06-12_blind_rough_flat_o30v480_/model_149.pt")
ROBOT = Path(__file__).resolve().parent / ".assets/spot_stowed_rake_lower.usda"


def terrain(stage):
    if not 1 <= stage <= 5:
        raise ValueError(stage)
    step = 0.1 if stage < 5 else 0.05
    axis = np.linspace(-10., 10., round(20 / step) + 1)
    x, y = np.meshgrid(axis, axis)
    if stage < 5:
        # x=-5~5 m에서 경사가 연속적으로 변하고 양 끝은 해당 단계의 경사 한계로 유지한다.
        slopes = 5 * (stage - 1) + np.clip((axis[:-1] + step / 2 + 5) / 2, 0, 5)
        profile = np.r_[0., np.cumsum(step * np.tan(np.radians(slopes)))]
        z = np.broadcast_to(profile - profile[len(axis)//2], x.shape).copy()
    else:
        rng = np.random.default_rng(116)
        z = 0.018*np.sin(x*5)*np.cos(y*4) + 0.012*np.sin(9*y + 3*x)
        for row in range(-6, 7, 3):
            for col in (-6, -2, 2, 6):
                # 8~14 cm 높이의 반원형 통나무와 6~13 cm의 둥근 돌을 번갈아 놓는다.
                if (row + col//2) % 2:
                    r = rng.uniform(.08, .14)
                    edge = np.maximum(np.abs(y-row)-.85, 0)
                    z += np.sqrt(np.maximum(0, r*r - (x-col)**2 - edge**2))
                else:
                    r = rng.uniform(.18, .32)
                    z += rng.uniform(.06, .13)*np.maximum(0, 1-((x-col)**2+(y-row)**2)/r**2)
    dy, dx = np.gradient(z, step)
    points = []
    for sx in (range(-5, 6) if stage < 5 else (-4, 0, 4)):
        for sy in range(-6, 7, 2 if stage < 5 else 3):
            i, j = round((sy+10)/step), round((sx+10)/step)
            angle = float(np.degrees(np.arctan(np.hypot(dx[i,j], dy[i,j]))))
            points.append(dict(x=sx, y=sy, z=float(z[i,j]), max_slope_deg=angle))
    return x, y, z, step, points


def generate(world, stage):
    world.mkdir(parents=True, exist_ok=True)
    x, y, z, step, points = terrain(stage)
    np.save(world / "terrain_height.npy", z.astype("float32"))
    meta = dict(origin_x=-10., origin_y=-10., resolution=step, file="terrain_height.npy",
                height_range_m=[float(z.min()), float(z.max())], shape=z.shape)
    (world / "terrain_meta.json").write_text(json.dumps(meta))
    (world / "spawn_points.json").write_text(json.dumps(dict(points=points)))
    n = len(z)
    idx = np.arange(z.size).reshape(z.shape)[:-1,:-1].ravel()
    faces = np.column_stack([idx, idx+1, idx+n+1, idx, idx+n+1, idx+n])
    mesh = world / "collision_mesh.usda"
    with mesh.open("w") as stream:
        stream.write('''#usda 1.0
(
    defaultPrim = "Terrain"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Terrain" {
    def Mesh "Surface" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    ) {
        bool physics:collisionEnabled = true
        uniform token physics:approximation = "none"
        uniform token subdivisionScheme = "none"
        color3f[] primvars:displayColor = [(0.34, 0.28, 0.21)]
        point3f[] points = [''')
        stream.write(','.join(f'({a:.3f},{b:.3f},{c:.6f})' for a,b,c in zip(x.flat,y.flat,z.flat)))
        stream.write(']\n        int[] faceVertexCounts = [' + ','.join(['3']*(2*len(idx))) + ']')
        stream.write('\n        int[] faceVertexIndices = [' + ','.join(map(str, faces.flat)) + ']\n    }\n}\n')
    return world
