"""PostFireMountain의 지형에 잔불·바위·통나무·그루터기·낙엽과 Flow 연기를 배치한다.
외부 에셋의 삼각형으로 정적 충돌체를 만들고 Isaac Lab용 지형·낙엽 메시를 별도 저장한다.
일반 Smooth 효과 장면도 같은 Flow 연기 설정을 앱 없이 USD 레이어에 기록한다.
Isaac Sim Script Editor에서 Stop 상태로 실행한다. postfire_world에 GT·높이·스폰 정보도 덮어쓴다.
통행은 배치용 근사 치수로 계산하고 스폰은 실제 충돌체와 Spot의 초기 자세 범위로 추가 검사한다.
"""

# PostFireMountain.usd 지형·바닥색(정점 색)을 가져와 잔불(노출 1종 exposed_ember)·돌·통나무·그루터기를 1:1:1:1로 고르게 배치 + 낙엽 큰 더미 LITTER_PILES 곳 + 옆면 단면 + Flow 연기(잔불마다). 나무는 넣지 않음. EMBERS_ENABLED=False 면 잔불·연기 없음(RL 보행용). Script Editor 실행(Stop 상태).
# 시맨틱: class + temperature 라벨 — exposed_ember 220~380°C(INTERFACE_SPEC 2.2, 잔불은 이 1종만), ground·rock·log·stump·litter(TEMPS_C). log·stump·litter 는 추가 클래스(스펙 반영 필요).
# 물리: 마찰 재질은 create_random_world.py 와 동일(GROUND_STATE). 낙엽 더미는 무른 충돌체(PhysX compliant contact, 발이 눌려 들어감), 잔불·연기는 충돌 없음. 통행 검사: 장애물 + 지형 경사 > SLOPE_LIMIT_DEG 를 막힌 곳으로 보고 스폰에서 모든 잔불에 닿는지 확인.

import asyncio
import glob
import json
import math
import os
import random
from collections import deque
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

# ---------------- 기본 ----------------
SEED = 0                              # 같은 seed = 같은 배치
REPO_CANDIDATES = [Path.home() / "rokey3_ws/Fire_Digger", Path.home() / "workspace/Fire_Digger"]
SRC_USD = "isaac_sim/PostFireMountain.usd"   # 지형 원본 (읽기만)
SRC_TERRAIN = "/World/ForestFloor"            # 원본 지형 메시 (201×201, 0.1 m, map −10~10 m)
SRC_LOOK = "/World/Looks/PostFire/BurntSoil"  # 원본 바닥 재질 (정점 색 displayColor)
# 출력: isaac_sim/postfire_world/{terrain_height.npy, terrain_meta.json, world_gt.json, embers_gt.json, collision_mesh.usd, litter_collision.usd} (map 좌표 m). 원본 PostFireMountain.usd 는 읽기만 함.
# RL(Spot 기본 정책 파인튜닝, 이 맵 하나): collision_mesh.usd = 지형 + 돌·통나무·그루터기 충돌체만 합친 삼각형 메시 1개 (Isaac Lab terrain_type="usd", 낙엽·잔불·연기 제외),
# litter_collision.usd = 낙엽 더미 무른 충돌 메시 (compliant 재질 포함, 지형과 따로 정적 에셋으로 추가),
# spawn_points.json = 맵 전체에 고르게 뽑은 시작점 (통행 가능·국소 경사 ≤ 20°·장애물·낙엽 더미 밖, z = 지면, 점마다 max_slope_deg).
OUT_SUBDIR = "isaac_sim/postfire_world"
COLLISION_MESH_FILE = "collision_mesh.usd"  # RL(Isaac Lab) 용: 지형 + 돌·통나무·그루터기를 합친 정적 메시 1개
LITTER_COLLISION_FILE = "litter_collision.usd"  # RL 용: 낙엽 더미 무른 충돌 메시 (compliant 재질, 지형 위에 따로 얹음)
ROOT = "/World/PostFireWorld"
SMOKE_PATH = "/World/PostFireSmoke"           # Flow 는 삭제·재생성에 프레임 대기가 필요해서 ROOT 밖에 둠
DEACTIVATE_PATHS = ["/World/ForestFloor", "/World/Trees", "/World/Embers", "/World/RoughTerrain", "/World/Rocks",
                    "/World/TerrainSection", "/World/RoughWorld", "/World/RandomWorld"]
HALF_M = 10.0
GRID_M = 0.1

# ---------------- 개수 (종류 1:1:1:1:1, 형태도 같은 비율) ----------------
EMBERS_ENABLED = True                 # False: 잔불(과 연기) 없이 RL 보행용 맵만 (embers_gt.json 은 빈 목록). 바꾸면 다른 물체 배치도 바뀜
N_PER_TYPE = 8                        # 종류당 개수. 형태가 2가지인 종류는 절반씩 (짝수 권장)
EMBEDDED_ROCK_RATIO = 0.5             # 돌 중 땅에 박힌 비율 (나머지는 지면 위)

# ---------------- 통행 (Spot) ----------------
SLOPE_LIMIT_DEG = 30.0                # 이보다 가파르면 못 지나감 (Spot 스펙)
OBSTACLE_MAX_SLOPE_DEG = 23.0         # 지면 위 돌·통나무·그루터기는 이 경사 이하인 곳에만
STEP_OK_M = 0.15                      # 이 높이 이하 돌출(박힌 돌)은 밟고 넘어감 → 막힌 곳으로 안 봄
PASSAGE_M = 1.2                       # 장애물끼리 가장자리 사이 최소 간격 (Spot 폭 ≈ 0.5 m + 여유)
ROBOT_RADIUS_M = 0.4                  # 통행 검사 때 장애물을 이만큼 부풀림
EMBER_REACH_M = 1.0                   # 잔불 중심에서 이 거리 안의 통행 가능 칸에 닿으면 "도달 가능"
SPAWN_CLEAR_M = 2.5                   # 스폰 주변 빈 반경
EDGE_M = 0.8                          # 맵 가장자리 여백
CANDIDATES = 40                       # 물체 하나 놓을 때 뽑는 후보 수 (가장 멀리 떨어진 후보 선택 → 고르게)
LAYOUT_TRIES = 20                     # 통행 검사 실패 시 배치 전체 재시도 횟수

# ---------------- RL 스폰 후보 (Spot 기본 정책 파인튜닝, 한 맵에서 여러 시작점) ----------------
SPAWN_POINTS_FILE = "spawn_points.json"
SPAWN_MAX_SLOPE_DEG = 20.0            # 반경 SPAWN_SLOPE_R_M 안 최대 경사 ≤ 이 값. 점마다 max_slope_deg 저장 → 학습 초반 ≤15° 만 쓰다 넓힘 (15°면 맵 14%·74개로 치우침)
SPAWN_SLOPE_R_M = 0.5                 # Spot 몸통 길이 ≈ 1.1 m 의 절반
SPAWN_EDGE_M = 1.0                    # 맵 가장자리 여백
SPAWN_MIN_DIST_M = 1.0                # 후보끼리 최소 간격 (맵 전체에 고르게)
# 접힌 갈퀴 바깥 모서리 0.714 m, 초기 관절 ±0.2 rad 표본에서 발 최대 약 0.703 m. yaw 전 방향을 포함한다.
SPAWN_RADIUS_M = 0.75
SPAWN_XY_NOISE_M = 0.20               # postfire_env_cfg.py의 reset_base.xy_noise_m (X·Y 각 축)
SPAWN_BASE_Z_HINT_M = 0.6             # 참고값: 지면 위 몸통 높이 (Isaac Lab Spot 초기 자세 값으로 확인 후 학습 쪽에서 사용)

# ---------------- 물체 크기 (m) ----------------
EMBER_DIAMETER_M, EMBER_THICKNESS_M, EMBER_TEMP_C = 0.15, (0.03, 0.05), (220, 380)
BURIED_EMBER_RATIO = 0.5              # 잔불 중 지중 잔불(buried_ember_zone + soil_cover) 비율 (짝수 인덱스)
BURIED_EMBER_TEMP_C = (55, 95)        # INTERFACE_SPEC 2.2: 1차 의심 구역(buried_ember_zone) 표면 온도 (°C)
SOIL_COVER_CLODS = 16                 # 지중 잔불 상부 물리 낙엽·부엽토 덮개 조각 수 (갈퀴 굴착 제거 대상)
ROCK_SURFACE_R_M = (0.25, 0.45)       # 지면 위 돌 반경
ROCK_EMBED_R_M = (0.30, 0.55)         # 박힌 돌 반경
ROCK_EMBED_EXPOSED_M = (0.06, 0.13)   # 박힌 돌이 땅 위로 나온 높이 (≤ STEP_OK_M)
LOG_WHOLE = {"length": (2.0, 2.8), "radius": (0.12, 0.17)}    # 통째로 탄 통나무
LOG_BROKEN = {"length": (0.9, 1.4), "radius": (0.15, 0.20)}   # 부러진 짧은 통나무
STUMP_LOW = {"height": (0.25, 0.40), "radius": (0.28, 0.38)}  # 낮고 넓은 그루터기
STUMP_TALL = {"height": (0.55, 0.85), "radius": (0.17, 0.24)} # 높고 쪼개진 그루터기
# ---------------- 낙엽 더미 (활엽 1종, 큰 더미 몇 곳) ----------------
LITTER_PILES = 2                      # 낙엽 더미 개수
LITTER_PILE_R_M = (1.4, 1.9)          # 더미 반경
LITTER_PILE_H_M = (0.12, 0.18)        # 더미 가운데 높이 (둔덕 = 충돌체 윗면). 가장자리로 갈수록 0
LITTER_FLUFF_M = 0.05                 # 잎이 둔덕 위로 쌓이는 두께 (여러 겹, 가장자리는 절반)
LITTER_LEAVES_PER_M2 = 520            # 잎 밀도 (잎 1장 ≈ 0.12 m → 약 5~6겹, 둔덕이 거의 안 보임)
LITTER_LEAF_TILT_DEG = 40.0           # 잎마다 둔덕 면에서 기울어지는 최대 각 (푹신한 느낌)
LITTER_MAX_SLOPE_DEG = 26.0           # 더미는 이 경사 이하인 곳에만
# 무른 충돌 (PhysX compliant contact). 강성·감쇠 단위는 N/m·N·s/m = kg/s²·kg/s → 스테이지 길이 단위(cm/m)와 무관.
# Spot ≈ 32 kg(+팔 ≈ 8 kg) → 디딤발 2개면 발 하나 ≈ 200 N → 강성 2500 이면 약 8 cm 눌림 (둔덕 높이보다 깊으면 바닥 지면이 받침)
LITTER_COMPLIANT = {"stiffness": 2500.0, "damping": 250.0}
LITTER_COMPLIANT_RAND = {"stiffness": (1500.0, 6000.0), "damping": (150.0, 500.0)}   # RL 랜덤화 권장 범위 (메타에 기록만)

# ---------------- 시맨틱 온도 (°C) ----------------
TEMPS_C = {"ground": 20, "rock": 50, "log": 35, "stump": 25, "litter": 22}

# ---------------- 물리 (create_random_world.py 와 동일) ----------------
GROUND_STATE = "dry_soil_ash"         # "dry_soil_ash" | "dry_litter" | "wet_litter"
GROUND_FRICTION = {"dry_soil_ash": (0.8, 0.7), "dry_litter": (0.6, 0.5), "wet_litter": (0.38, 0.32)}
OBJECT_FRICTION = {"rock": (0.8, 0.7), "log": (0.5, 0.4), "stump": (0.6, 0.5), "litter": (0.6, 0.5)}   # litter = dry_litter
FRICTION_COMBINE = "average"          # PhysX 기본. "multiply" 는 Spot 발 마찰을 1.0 으로 확인한 뒤에만

# ---------------- 연기 (Flow, RGB 전용) ----------------
SMOKE_ENABLED = True                  # False 면 연기 안 만듦 (FPS 가 낮을 때)
SMOKE_RADIUS_M = 0.08                 # 방출구 반경 (FLOW_smoke_setup.md 권장 5~10 cm)
SMOKE_CELL_M = 0.03                   # Flow 격자 크기. 작으면 세밀하지만 GPU·블록 사용 증가
SMOKE_DENSITY = 1.0                   # 가장 센 잔불(380°C)의 방출 연기 농도. 잔불마다 × 세기(_smoke_strength)
SMOKE_AMBIENT_C = 20.0                # 세기 0 기준 온도 (지면 온도)
SMOKE_MIN_STRENGTH = 0.05             # 이보다 약하면 방출구 안 만듦
SMOKE_MAX_SOURCES = 8                 # 방출구 개수 상한 (센 순서로 선택). FPS 측정은 3 으로 시작
SMOKE_TEMP = 0.6                      # 방출 온도 (부력 → 올라가는 속도)
SMOKE_FADE = 1.2                      # 연기 사라지는 속도 (클수록 기둥이 짧음)
SMOKE_ATTENUATION = 0.08              # 렌더 불투명도 (클수록 진함)
SMOKE_GRAY = (0.35, 0.34, 0.33)       # 연기 색
SMOKE_PLUME_M = {"height": 1.5, "radius": 0.5}   # YOLO 투영 박스용 기둥 크기 추정값 (Isaac 에서 눈으로 보고 맞춤)
SMOKE_LAYER = 8                       # Flow 레이어 (create_flow_fire.py 는 7)
PRESET_CELL = 0.5                     # Fire 프리셋 격자 크기 (cm 스테이지 기준). 움직임 배율 = SMOKE_CELL_M / 이 값

# ---------------- 실사 겉모습 에셋 (convert_debris_assets.py 결과, 출처 isaac_sim/assets/CREDITS.md) ----------------
USE_ASSET_VISUALS = True              # False 거나 파일이 없으면 기존 도형을 그대로 보여 줌
DEBRIS_ASSET_DIR = "isaac_sim/assets/debris"
VISUAL_ASSETS = {"rock": ["rock_76.usd"], "log": ["log_dry.usd"], "stump": ["stump_a.usd", "stump_b.usd"]}   # 여러 개면 물체마다 번갈아
LEAF_ATLAS = "textures/leafset030_{}.png"   # 활엽 낙엽: 4×4 아틀라스(ambientCG LeafSet030) 잎 모양 사각형, 없으면 납작한 원기둥
LEAF_SIZE_M = 0.12                    # 아틀라스 한 칸이 덮는 크기 (잎 길이 ≈ 0.8 칸)
LEAF_BRIGHTNESS = 0.8                 # 잎 색 배율 (1 = 원본 마른 잎 색)
# 겉모습: 돌·통나무·그루터기는 isaac_sim/assets/debris/ 실사 모델(convert_debris_assets.py, 출처 assets/CREDITS.md)을 쓰고 해당 외형과 같은 삼각형을 충돌에 사용함. 낙엽은 활엽 1종(아틀라스 잎 사각형)을 둔덕 위에 여러 겹·여러 각도로 쌓음.
# 에셋이 없을 때만 기존 도형의 충돌을 유지한다. 배치 난수 순서는 양쪽 모두 같다.

COLORS = {"char": (0.045, 0.04, 0.035), "log": (0.16, 0.12, 0.09), "log_char": (0.06, 0.05, 0.045),
          "stump": (0.20, 0.14, 0.09), "stump_cut": (0.30, 0.22, 0.14),
          "rock": [(0.52, 0.51, 0.48), (0.44, 0.43, 0.41), (0.36, 0.35, 0.33)],
          "leaf": [(0.36, 0.22, 0.10), (0.28, 0.17, 0.08), (0.45, 0.30, 0.14)], "humus": (0.07, 0.045, 0.025),
          "topsoil": (0.10, 0.08, 0.07), "soil": (0.42, 0.29, 0.18), "bedrock": (0.50, 0.49, 0.46)}


# ======================= 공용 =======================
def _repo():
    for p in REPO_CANDIDATES:
        if (p / SRC_USD).exists():
            return p
    raise FileNotFoundError(f"{SRC_USD} 없음: {[str(p) for p in REPO_CANDIDATES]}")


def _apply_label(prim, label, instance_name="class"):
    try:
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name=instance_name)
    except ImportError:  # 구버전 호환
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label=instance_name)


def _label(prim, cls, temp_c):
    _apply_label(prim, cls)
    _apply_label(prim, str(int(temp_c)), instance_name="temperature")


def _slope_deg(H):
    gy, gx = np.gradient(H, GRID_M)
    return np.degrees(np.arctan(np.hypot(gx, gy))), gx, gy


def _idx(x, y, n):
    return (min(max(int(round((x + HALF_M) / GRID_M)), 0), n - 1),
            min(max(int(round((y + HALF_M) / GRID_M)), 0), n - 1))


def _height_at(H, x, y):
    fx, fy = (x + HALF_M) / GRID_M, (y + HALF_M) / GRID_M
    n = H.shape[0] - 1
    ix, iy = min(max(int(fx), 0), n - 1), min(max(int(fy), 0), n - 1)
    tx, ty = min(max(fx - ix, 0.0), 1.0), min(max(fy - iy, 0.0), 1.0)
    return float((H[iy, ix] * (1 - tx) + H[iy, ix + 1] * tx) * (1 - ty)
                 + (H[iy + 1, ix] * (1 - tx) + H[iy + 1, ix + 1] * tx) * ty)


def _grad_at(H, x, y, e=0.3):
    return ((_height_at(H, x + e, y) - _height_at(H, x - e, y)) / (2 * e),
            (_height_at(H, x, y + e) - _height_at(H, x, y - e)) / (2 * e))


def _tilt_deg(H, x, y):
    """물체 Z축을 지면 법선에 맞추는 (rx, ry). xformOp 순서 translate → rotateXYZ(tilt) → rotateZ(yaw)."""
    gx, gy = _grad_at(H, x, y)
    return math.degrees(math.atan(gy)), -math.degrees(math.atan(gx))


def _max_slope_in(slope, x, y, r):
    n = slope.shape[0]
    ix, iy = _idx(x, y, n)
    k = max(int(math.ceil(r / GRID_M)), 1)
    return float(slope[max(iy - k, 0):iy + k + 1, max(ix - k, 0):ix + k + 1].max())


def _xform(stage, path, u, t=(0, 0, 0), tilt=(0, 0), yaw=0.0, scale=None):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*[v * u for v in t]))
    if tilt != (0, 0):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(tilt[0]), float(tilt[1]), 0.0))
    if yaw:
        xf.AddRotateZOp().Set(float(yaw))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))
    return xf


_ASSET_FILES = {}                      # main() 에서 채움: 종류 → 존재하는 정규화 USD 절대 경로 목록


def _asset_visual(stage, path, kind, u, scale, proxy, phys):
    """정규화 에셋(크기 1)을 path 에 reference 하고 scale (m) 배. 없으면 None (도형 유지)."""
    files = _ASSET_FILES.get(kind) or []
    if not files:
        return None
    f = files[sum(map(ord, path)) % len(files)]                    # 경로로 고름 → rng 소비 없음 (배치·치수 재현성 유지)
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddScaleOp().Set(Gf.Vec3f(*[float(v) * u for v in scale]))
    xf.GetPrim().GetReferences().AddReference(f)
    _replace_asset_collider(xf.GetPrim(), proxy, phys)
    return xf


def _hide(*prims):
    for p in prims:
        UsdGeom.Imageable(p).MakeInvisible()                       # 렌더·depth·semantic 에서 빠짐, PhysX 충돌은 유지


def _close_asset_base(v, f, path):
    """stump_b의 열린 밑면만 닫는다. 옆면·뿌리 사이를 볼록 껍질로 메우지 않는다."""
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    rim = edges[first[counts == 1]]
    if np.any(counts > 2):
        raise ValueError(f"세 면 이상이 공유하는 충돌 모서리: {path}")
    if not len(rim):
        return v, f
    # 정규화한 모델의 로컬 Z 최하단에서 중심을 향해 부채꼴로 분할할 수 있어야 한다.
    a, b = v[rim[:, 0]], v[rim[:, 1]]
    center = a.mean(axis=0)
    if (not np.allclose(a[:, 2], v[:, 2].min(), rtol=0, atol=1e-6)
            or not np.array_equal(np.sort(rim[:, 0]), np.sort(rim[:, 1]))
            or np.any(np.cross(a - center, b - center)[:, 2] <= 0)):
        raise ValueError(f"평평한 밑면 외에 열린 충돌 표면이 있음: {path}")
    cap = np.column_stack((rim[:, 1], rim[:, 0], np.full(len(rim), len(v))))
    return np.vstack((v, center)), np.vstack((f, cap))


def _replace_asset_collider(visual, proxy, phys):
    """외부 모델을 부모 좌표로 한 번만 변환해 씬과 RL 내보내기가 같은 삼각형을 쓰게 한다."""
    stage = visual.GetStage()
    parent = visual.GetParent()
    meshes = [p for p in Usd.PrimRange(visual) if p.IsA(UsdGeom.Mesh)
              and UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.invisible]
    # 현재 정규화 에셋 4종은 각각 단일 삼각형 메시다. 깨진 참조를 빈 충돌체로 내보내지 않는다.
    if len(meshes) != 1 or proxy.GetParent() != parent:
        raise ValueError(f"충돌체용 단일 메시 또는 부모 경로 확인 필요: {visual.GetPath()}")
    source = meshes[0]
    mesh = UsdGeom.Mesh(source)
    if set(mesh.GetFaceVertexCountsAttr().Get()) != {3} or mesh.GetSubdivisionSchemeAttr().Get() != "none":
        raise ValueError(f"삼각형으로 변환된 에셋 필요: {source.GetPath()}")
    transform, reset = UsdGeom.XformCache().ComputeRelativeTransform(source, parent)
    if reset:
        raise ValueError(f"부모 변환을 무시하는 에셋: {source.GetPath()}")
    v = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    v = (np.c_[v, np.ones(len(v))] @ np.asarray(transform))[:, :3]
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
    if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError(f"잘못된 충돌 정점 또는 면 인덱스: {source.GetPath()}")
    if (mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (transform.GetDeterminant() < 0):
        f = f[:, [0, 2, 1]]
    v, f = _close_asset_base(v, f, source.GetPath())
    collider = UsdGeom.Mesh.Define(stage, parent.GetPath().AppendChild("Collider"))
    collider.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
    collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
    collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.astype(np.int32).ravel()))
    collider.CreateSubdivisionSchemeAttr("none")
    collider.CreateExtentAttr([Gf.Vec3f(*v.min(axis=0).tolist()), Gf.Vec3f(*v.max(axis=0).tolist())])
    _collider(collider.GetPrim(), "none")
    _bind_physics(collider.GetPrim(), phys)
    _hide(collider.GetPrim())
    # visibility만 끄면 이전 도형까지 중복 충돌한다.
    proxy.RemoveAPI(UsdPhysics.CollisionAPI)
    if proxy.HasAPI(UsdPhysics.MeshCollisionAPI):
        proxy.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    return collider.GetPrim()


def _place_gprim(gprim, u, t=(0, 0, 0), rot=None, scale=None):
    gprim.AddTranslateOp().Set(Gf.Vec3d(*[v * u for v in t]))
    if rot is not None:
        gprim.AddRotateXYZOp().Set(Gf.Vec3f(*rot))
    if scale is not None:
        gprim.AddScaleOp().Set(Gf.Vec3f(*scale))


def _preview_mat(stage, path, color, rough=0.9, emissive=None):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _leaf_atlas_mat(stage, path, tex):
    """낙엽 아틀라스 재질: 색(sRGB) + opacity 로 잎 모양만 남김(opacityThreshold, 컷아웃) + roughness."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
    rd = UsdShade.Shader.Define(stage, f"{path}/UV")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    for key, inp, out, typ in (("color", "diffuseColor", "rgb", Sdf.ValueTypeNames.Color3f),
                               ("opacity", "opacity", "r", Sdf.ValueTypeNames.Float),
                               ("roughness", "roughness", "r", Sdf.ValueTypeNames.Float)):
        t = UsdShade.Shader.Define(stage, f"{path}/Tex_{key}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex[key])
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if key == "color" else "raw")
        if key == "color":
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(LEAF_BRIGHTNESS, LEAF_BRIGHTNESS, LEAF_BRIGHTNESS, 1))
        sh.CreateInput(inp, typ).ConnectToSource(
            t.CreateOutput(out, Sdf.ValueTypeNames.Float3 if out == "rgb" else Sdf.ValueTypeNames.Float))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _physics_mat(stage, path, static, dynamic, compliant=None):
    """마찰 재질. compliant={"stiffness", "damping"} 이면 PhysX 무른 접촉(스프링·감쇠로 눌려 들어감)."""
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(static))
    api.CreateDynamicFrictionAttr(float(dynamic))
    api.CreateRestitutionAttr(0.0)
    try:
        from pxr import PhysxSchema
        px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        px.CreateFrictionCombineModeAttr(FRICTION_COMBINE)
        px.CreateRestitutionCombineModeAttr("min")
        if compliant:
            px.CreateCompliantContactStiffnessAttr(float(compliant["stiffness"]))
            px.CreateCompliantContactDampingAttr(float(compliant["damping"]))
    except ImportError:
        if compliant:
            print(f"[postfire] WARN: PhysxSchema 없음 → {path} 무른 접촉 못 넣음 (단단한 충돌)")
    return mat


def _bind_physics(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _collider(prim, approx=None):
    UsdPhysics.CollisionAPI.Apply(prim)
    if approx is not None:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approx)


# ======================= 지형 (PostFireMountain 복사) =======================
def _copy_terrain(stage, src_path, u):
    """원본 지형 메시·바닥 재질을 ROOT 아래로 복사. 반환: (지형 prim, 높이맵 H[iy, ix])."""
    src = Sdf.Layer.FindOrOpen(str(src_path))
    if src is None or not src.GetPrimAtPath(SRC_TERRAIN):
        raise RuntimeError(f"{src_path} 에 {SRC_TERRAIN} 없음")
    dst = stage.GetRootLayer()
    t_path, l_path = f"{ROOT}/Terrain", f"{ROOT}/Looks/BurntSoil"
    if not Sdf.CopySpec(src, SRC_TERRAIN, dst, t_path) or not Sdf.CopySpec(src, SRC_LOOK, dst, l_path):
        raise RuntimeError("지형·재질 복사 실패")
    spec = dst.GetPrimAtPath(t_path)                               # 원본 파일을 열고 두 번째 실행하면 원본 지형의 active=false
    for key in ("active", "hidden"):                               # (DEACTIVATE_PATHS)까지 복사돼 땅이 사라짐 → 지움
        if spec.HasInfo(key):
            spec.ClearInfo(key)
    vis = spec.attributes.get("visibility")
    if vis is not None:
        spec.RemoveProperty(vis)
    prim = stage.GetPrimAtPath(t_path)
    _bind(prim, UsdShade.Material(stage.GetPrimAtPath(l_path)))
    src_mpu = float(src.pseudoRoot.GetInfo("metersPerUnit")) if src.pseudoRoot.HasInfo("metersPerUnit") else 1.0
    s = src_mpu * u                                                # 원본 단위 → 이 스테이지 단위
    if abs(s - 1.0) > 1e-9:
        UsdGeom.Xformable(prim).AddScaleOp().Set(Gf.Vec3f(s, s, s))
    pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), np.float64) * src_mpu   # m
    n = int(round(2 * HALF_M / GRID_M)) + 1
    if len(pts) != n * n:
        raise RuntimeError(f"지형 정점 {len(pts)}개 ≠ {n}×{n} — 격자 지형이 아님")
    ix = np.rint((pts[:, 0] + HALF_M) / GRID_M).astype(int)
    iy = np.rint((pts[:, 1] + HALF_M) / GRID_M).astype(int)
    if ix.min() < 0 or iy.min() < 0 or ix.max() >= n or iy.max() >= n:
        raise RuntimeError("지형 범위가 map −10~10 m 가 아님")
    H = np.full((n, n), np.nan)
    H[iy, ix] = pts[:, 2]
    if np.isnan(H).any():
        raise RuntimeError("지형 격자에 빈 칸이 있음")
    return prim, H


def _flattest_spawn(slope, xs):
    """가장자리 2 m 안쪽에서 반경 1 m 안 최대 경사가 가장 작은 점."""
    k, best = 10, None
    n = len(xs)
    lo = int(2.0 / GRID_M)
    for iy in range(lo, n - lo, 5):
        for ix in range(lo, n - lo, 5):
            m = float(slope[iy - k:iy + k + 1, ix - k:ix + k + 1].max())
            if best is None or m < best[0]:
                best = (m, float(xs[ix]), float(xs[iy]))
    return best


def _build_section(stage, rng, xs, H, u, mats):
    """네 가장자리 단면: 탄 표토 → 흙(경계 구불구불) → 암반. 보기용 (충돌·라벨 없음)."""
    UsdGeom.Xform.Define(stage, f"{ROOT}/Section")
    base_z = float(H.min()) - 2.5
    n = len(xs)
    sides = {"South": (xs, np.full(n, -HALF_M), H[0, :]), "North": (xs, np.full(n, HALF_M), H[-1, :]),
             "West": (np.full(n, -HALF_M), xs, H[:, 0]), "East": (np.full(n, HALF_M), xs, H[:, -1])}
    i = np.arange(n - 1)
    for name, (ex, ey, h) in sides.items():
        wob = np.zeros(n)
        for _ in range(4):
            wob += np.cos(2 * math.pi / rng.uniform(1.5, 5.0) * xs + rng.uniform(0, 2 * math.pi))
        wob /= np.abs(wob).max()
        z_rows = [h, h - 0.15, np.maximum(h - 1.0 * (1 + 0.35 * wob), base_z + 0.3), np.full(n, base_z)]
        pts = np.concatenate([np.stack([ex, ey, z], axis=1) for z in z_rows]) * u
        quads = np.concatenate([np.stack([l * n + i, l * n + i + 1, (l + 1) * n + i + 1, (l + 1) * n + i], axis=1)
                                for l in range(3)])
        mesh = UsdGeom.Mesh.Define(stage, f"{ROOT}/Section/{name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.ravel().astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(axis=0).tolist()), Gf.Vec3f(*pts.max(axis=0).tolist())])
        for l, layer in enumerate(("topsoil", "soil", "bedrock")):
            faces = np.arange(l * (n - 1), (l + 1) * (n - 1), dtype=np.int32)
            sub = UsdGeom.Subset.CreateGeomSubset(mesh, layer, UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(faces),
                                                  UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping)
            _bind(sub.GetPrim(), mats[layer])
    return base_z


# ======================= 배치 계획 (USD 없이 숫자만) =======================
def _type_list():
    """종류·형태 목록 (잔불·돌·통나무·그루터기 1:1:1:1, 형태는 절반씩) + 낙엽 더미. 라운드로빈 순서로 섞어 공간에 고르게 퍼지게."""
    n = N_PER_TYPE
    ne = int(round(n * EMBEDDED_ROCK_RATIO))
    groups = [["ember_exposed"] * n,                # 잔불은 노출 1종
              ["rock_embedded"] * ne + ["rock_surface"] * (n - ne),
              ["log_whole"] * (n // 2) + ["log_broken"] * (n - n // 2),
              ["stump_low"] * (n // 2) + ["stump_tall"] * (n - n // 2)]
    order = ["litter_pile"] * LITTER_PILES          # 큰 낙엽 더미를 맨 먼저 → 자리 확보
    for k in range(n):
        for g in (0, 2, 3, 1):                      # 큰 장애물(통나무·그루터기)을 앞쪽에 → 자리 확보
            if g == 0 and not EMBERS_ENABLED:
                continue
            order.append(groups[g][k])
    return order


def _sample_dims(rng, kind):
    if kind == "ember_exposed":
        return {"r": EMBER_DIAMETER_M / 2, "thickness": rng.uniform(*EMBER_THICKNESS_M)}
    if kind == "rock_surface":
        r = rng.uniform(*ROCK_SURFACE_R_M)
        return {"r": r, "rz": r * rng.uniform(0.6, 0.8)}
    if kind == "rock_embedded":
        r = rng.uniform(*ROCK_EMBED_R_M)
        return {"r": r, "rz": r * rng.uniform(0.45, 0.65), "exposed": rng.uniform(*ROCK_EMBED_EXPOSED_M)}
    if kind.startswith("log"):
        spec = LOG_WHOLE if kind == "log_whole" else LOG_BROKEN
        length = rng.uniform(*spec["length"])
        return {"r": length / 2, "length": length, "radius": rng.uniform(*spec["radius"])}
    if kind.startswith("stump"):
        spec = STUMP_LOW if kind == "stump_low" else STUMP_TALL
        return {"r": rng.uniform(*spec["radius"]), "height": rng.uniform(*spec["height"])}
    return {"r": rng.uniform(*LITTER_PILE_R_M), "h": rng.uniform(*LITTER_PILE_H_M)}


def _is_obstacle(kind):
    return kind in ("rock_surface", "log_whole", "log_broken", "stump_low", "stump_tall")


def _need_gap(a, b):
    """두 물체 중심 사이 최소 거리 (r_a + r_b + 간격)."""
    ka, kb = a["kind"], b["kind"]
    if _is_obstacle(ka) and _is_obstacle(kb):
        gap = PASSAGE_M
    elif ka.startswith("ember") and kb.startswith("ember"):
        gap = 2.0                                   # 잔불끼리 (탐지·연기 분리)
    elif ka.startswith("ember") or kb.startswith("ember"):
        gap = 0.6                                   # 잔불 주변은 비워 둠 (접근·열화상에서 가리지 않게)
    else:
        gap = 0.3
    return a["r"] + b["r"] + gap


def _log_yaw(H, x, y, rng):
    """통나무는 등고선 방향(경사 직각) ±20° — 굴러가지 않게, 양 끝 높이 차가 작게."""
    gx, gy = _grad_at(H, x, y)
    base = math.degrees(math.atan2(gy, gx)) + 90.0 if math.hypot(gx, gy) > 1e-3 else rng.uniform(0, 180)
    return base + rng.uniform(-20, 20)


def _plan_layout(rng, H, slope, spawn):
    lim = HALF_M - EDGE_M
    placed = []
    for kind in _type_list():
        dims = _sample_dims(rng, kind)
        best, n_ok = None, 0
        for _ in range(CANDIDATES * 25):
            if n_ok >= CANDIDATES:
                break
            r = dims["r"]
            x, y = rng.uniform(-lim + r, lim - r), rng.uniform(-lim + r, lim - r)
            if math.hypot(x - spawn[0], y - spawn[1]) < SPAWN_CLEAR_M + r:
                continue
            q = {"kind": kind, "x": x, "y": y, **dims}
            if any(math.hypot(x - p["x"], y - p["y"]) < _need_gap(q, p) for p in placed):
                continue
            ms = _max_slope_in(slope, x, y, min(r, 1.0))
            if _is_obstacle(kind) and ms > OBSTACLE_MAX_SLOPE_DEG:
                continue
            if kind.startswith("ember") and ms > 26.0:
                continue
            if kind == "litter_pile" and ms > LITTER_MAX_SLOPE_DEG:
                continue
            # 고르게: 이미 놓인 물체와의 최소 거리가 가장 큰 후보 선택 (같은 종류와의 거리는 2배 가중)
            score = min([math.hypot(x - p["x"], y - p["y"]) * (0.5 if p["kind"].split("_")[0] == kind.split("_")[0] else 1.0)
                         for p in placed] + [99.0])
            n_ok += 1
            if best is None or score > best[0]:
                best = (score, q)
        if best is None:
            return None, f"{kind} 자리 없음"
        q = best[1]
        if kind.startswith("log"):
            q["yaw"] = _log_yaw(H, q["x"], q["y"], rng)
        placed.append(q)
    return placed, ""


# ======================= 통행 검사 =======================
def _obstacle_height(H, xs, placed):
    """장애물 윗면의 지면 위 높이 (m) 격자. 낙엽·잔불은 충돌 없음 → 0."""
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    top = np.zeros_like(H)
    for q in placed:
        k, x, y = q["kind"], q["x"], q["y"]
        if k.startswith("rock"):
            h = q["exposed"] if k == "rock_embedded" else q["rz"]           # 지면 위 돌: 윗면 ≈ 중심 + rz (보수적으로 rz)
            d = np.hypot(X - x, Y - y) / q["r"]
            top = np.maximum(top, np.where(d < 1.0, h * np.sqrt(np.clip(1 - d * d, 0, 1)), 0.0))
        elif k.startswith("log"):
            a = math.radians(q["yaw"])
            ux, uy = math.cos(a), math.sin(a)
            t = np.clip((X - x) * ux + (Y - y) * uy, -q["length"] / 2, q["length"] / 2)
            d = np.hypot(X - (x + t * ux), Y - (y + t * uy))
            rr = q["radius"]
            top = np.maximum(top, np.where(d < rr, 2 * rr * np.sqrt(np.clip(1 - (d / rr) ** 2, 0, 1)), 0.0))
        elif k.startswith("stump"):
            top = np.maximum(top, np.where(np.hypot(X - x, Y - y) < q["r"], q["height"], 0.0))
    return top


def _dilate(mask, k):
    out = mask.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            if dx * dx + dy * dy > k * k:
                continue
            sh = np.zeros_like(mask)
            ys = slice(max(dy, 0), mask.shape[0] + min(dy, 0))
            yd = slice(max(-dy, 0), mask.shape[0] + min(-dy, 0))
            xs_ = slice(max(dx, 0), mask.shape[1] + min(dx, 0))
            xd = slice(max(-dx, 0), mask.shape[1] + min(-dx, 0))
            sh[yd, xd] = mask[ys, xs_]
            out |= sh
    return out


def _traversability(H, slope, xs, placed, spawn):
    """막힌 곳 = 장애물(높이 > STEP_OK_M) ∪ 지형 경사 > SLOPE_LIMIT_DEG, 로봇 반경만큼 부풀림. 스폰에서 BFS."""
    top = _obstacle_height(H, xs, placed)
    blocked = (top > STEP_OK_M) | (slope > SLOPE_LIMIT_DEG)
    blocked = _dilate(blocked, int(round(ROBOT_RADIUS_M / GRID_M)))
    n = H.shape[0]
    sx, sy = _idx(spawn[0], spawn[1], n)
    reach = np.zeros_like(blocked)
    if blocked[sy, sx]:
        return {"ok": False, "reason": "스폰이 막힘"}, top, reach, blocked
    dq = deque([(sy, sx)])
    reach[sy, sx] = True
    while dq:
        cy, cx = dq.popleft()
        for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
            if 0 <= ny < n and 0 <= nx < n and not reach[ny, nx] and not blocked[ny, nx]:
                reach[ny, nx] = True
                dq.append((ny, nx))
    free = ~blocked
    frac = float(reach.sum() / max(free.sum(), 1))
    k = int(round(EMBER_REACH_M / GRID_M))
    unreachable = []
    for q in placed:
        if q["kind"].startswith("ember"):
            ix, iy = _idx(q["x"], q["y"], n)
            if not reach[max(iy - k, 0):iy + k + 1, max(ix - k, 0):ix + k + 1].any():
                unreachable.append((round(q["x"], 2), round(q["y"], 2)))
    combined = _slope_deg(H + top)[0]
    info = {"ok": not unreachable and frac >= 0.9, "reachable_free_frac": round(frac, 3),
            "unreachable_embers": unreachable, "blocked_frac": round(float(blocked.mean()), 3),
            "terrain_slope_over_limit_frac": round(float((slope > SLOPE_LIMIT_DEG).mean()), 4),
            "combined_slope_over_limit_frac_excl_obstacles":
                round(float(((combined > SLOPE_LIMIT_DEG) & (top <= STEP_OK_M) & (top > 0)).mean()), 4)}
    if not info["ok"]:
        info["reason"] = f"도달 못 하는 잔불 {unreachable}, 도달 가능 비율 {frac:.2f}"
    return info, top, reach, blocked


# ======================= 물체 =======================
def _icosphere(subdiv=2):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdiv):
        cache, nf = {}, []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = v[i] + v[j]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f, np.int32)


_ICO = None


def _rock_mesh(stage, path, rng, rx, ry, rz, u, mat, phys):
    global _ICO
    if _ICO is None:
        _ICO = _icosphere(2)
    v, f = _ICO
    disp = np.ones(len(v))
    for _ in range(6):                                            # 울퉁불퉁 + 한쪽이 깎인 바위
        d = np.array([rng.gauss(0, 1) for _ in range(3)])
        d /= np.linalg.norm(d)
        disp += rng.uniform(0.04, 0.12) * np.cos(rng.uniform(2.0, 5.0) * (v @ d) + rng.uniform(0, 2 * math.pi))
    v = v * disp[:, None] * np.array([rx, ry, rz])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((v * u).astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*(v.min(axis=0) * u).tolist()), Gf.Vec3f(*(v.max(axis=0) * u).tolist())])
    _collider(mesh.GetPrim(), "convexHull")
    _bind(mesh.GetPrim(), mat)
    _bind_physics(mesh.GetPrim(), phys)
    return float(v[:, 2].max())


def _build_rock(stage, path, rng, q, H, u, mats, phys):
    x, y, r = q["x"], q["y"], q["r"]
    rx, ry = r * rng.uniform(0.9, 1.1), r * rng.uniform(0.75, 1.0)
    hc = _height_at(H, x, y)
    foot = min(_height_at(H, x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False))
    rz = q["rz"]
    root = _xform(stage, path, u, (x, y, 0.0), _tilt_deg(H, x, y), rng.uniform(0, 360))
    top = _rock_mesh(stage, f"{path}/Mesh", rng, rx, ry, rz, u, mats["rock"][rng.randrange(3)], phys)
    proxy = stage.GetPrimAtPath(f"{path}/Mesh")
    if _asset_visual(stage, f"{path}/Visual", "rock", u, (rx, ry, top), proxy, phys) is not None:   # 윗면 높이를 충돌 메시와 같게
        _hide(proxy)
    if q["kind"] == "rock_embedded":
        zc = hc + q["exposed"] - top                               # 실제 메시 윗면이 지면 위 exposed m 만 나오게
    else:
        zc = max(min(foot, hc) - 0.2 * rz, hc - 0.4 * rz)          # 내리막 쪽까지 닿게 조금 묻음 (뜨지 않게)
    UsdGeom.Xformable(root.GetPrim()).GetOrderedXformOps()[0].Set(Gf.Vec3d(x * u, y * u, zc * u))
    return root, {"radius_m": round(max(rx, ry), 2), "exposed_m": round(zc + top - hc, 2),
                  "embedded": q["kind"] == "rock_embedded"}


def _build_log(stage, path, rng, q, H, u, mats, phys):
    x, y, length, radius, yaw = q["x"], q["y"], q["length"], q["radius"], q["yaw"]
    a = math.radians(yaw)
    h1 = _height_at(H, x - length / 2 * math.cos(a), y - length / 2 * math.sin(a))
    h2 = _height_at(H, x + length / 2 * math.cos(a), y + length / 2 * math.sin(a))
    pitch = -math.degrees(math.atan2(h2 - h1, length))            # 축(+X) 방향 기울기를 양 끝 지면에 맞춤
    root = _xform(stage, path, u, (x, y, (h1 + h2) / 2 + radius * 0.7), yaw=yaw)
    body = UsdGeom.Xform.Define(stage, f"{path}/Axis")
    body.AddRotateYOp().Set(float(pitch))
    cap = UsdGeom.Capsule.Define(stage, f"{path}/Axis/Body")
    cap.CreateAxisAttr("X")
    cap.CreateRadiusAttr(radius * u)
    cap.CreateHeightAttr(max(length - 2 * radius, 0.05) * u)
    _bind(cap.GetPrim(), mats["log"])
    _collider(cap.GetPrim())
    _bind_physics(cap.GetPrim(), phys)
    char = UsdGeom.Cylinder.Define(stage, f"{path}/Axis/Char")    # 윗면 탄 껍질 (보기용)
    char.CreateAxisAttr("X")
    char.CreateRadiusAttr(radius * 1.03 * u)
    char.CreateHeightAttr(length * rng.uniform(0.4, 0.8) * u)
    _place_gprim(char, u, (rng.uniform(-0.2, 0.2) * length, 0, radius * 0.15), scale=(1.0, 1.0, 0.9))
    _bind(char.GetPrim(), mats["log_char"])
    if q["kind"] == "log_broken":                                  # 부러진 끝: 쪼개진 나무 조각 (원뿔)
        for k, side in enumerate((-1, 1)):
            for j in range(rng.randint(2, 3)):
                cone = UsdGeom.Cone.Define(stage, f"{path}/Axis/Splinter_{k}_{j}")
                cone.CreateAxisAttr("X")
                cone.CreateRadiusAttr(radius * rng.uniform(0.25, 0.45) * u)
                cone.CreateHeightAttr(radius * rng.uniform(0.8, 1.5) * u)
                off = (side * (length / 2 - radius * 0.3), rng.uniform(-0.5, 0.5) * radius, rng.uniform(-0.4, 0.4) * radius)
                _place_gprim(cone, u, off, rot=(0, 0, 0 if side > 0 else 180))
                _bind(cone.GetPrim(), mats["stump_cut"])
    if _asset_visual(stage, f"{path}/Axis/Visual", "log", u, (length, radius, radius), cap.GetPrim(), phys) is not None:
        _hide(*[c for c in stage.GetPrimAtPath(f"{path}/Axis").GetChildren() if c.GetName() != "Visual"])
    return root, {"type": "whole" if q["kind"] == "log_whole" else "broken", "length_m": round(length, 2),
                  "radius_m": round(radius, 3), "yaw_deg": round(yaw, 1)}


def _build_stump(stage, path, rng, q, H, u, mats, phys):
    x, y, r, h = q["x"], q["y"], q["r"], q["height"]
    foot = min(_height_at(H, x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False))
    base = foot - 0.05                                             # 가장 낮은 쪽 지면보다 조금 아래 → 뜨는 곳 없음
    hc = _height_at(H, x, y)
    hh = h + (hc - base)                                           # 지면(중심) 위 높이가 h 가 되게
    root = _xform(stage, path, u, (x, y, base), yaw=rng.uniform(0, 360))
    cyl = UsdGeom.Cylinder.Define(stage, f"{path}/Body")
    cyl.CreateRadiusAttr(r * u)
    cyl.CreateHeightAttr(hh * u)
    _place_gprim(cyl, u, (0, 0, hh / 2))
    _bind(cyl.GetPrim(), mats["stump"])
    _collider(cyl.GetPrim())
    _bind_physics(cyl.GetPrim(), phys)
    if q["kind"] == "stump_low":                                   # 낮고 넓음: 뿌리 퍼짐 + 탄 윗면
        flare = UsdGeom.Cone.Define(stage, f"{path}/Flare")
        flare.CreateRadiusAttr(r * 1.35 * u)
        flare.CreateHeightAttr(min(hh, 0.25 + (hc - base)) * u)
        _place_gprim(flare, u, (0, 0, min(hh, 0.25 + (hc - base)) / 2))
        _bind(flare.GetPrim(), mats["char"])
        top = UsdGeom.Cylinder.Define(stage, f"{path}/CharTop")
        top.CreateRadiusAttr(r * 1.01 * u)
        top.CreateHeightAttr(0.04 * u)
        _place_gprim(top, u, (0, 0, hh))
        _bind(top.GetPrim(), mats["char"])
    else:                                                          # 높고 쪼개짐: 위쪽 갈라진 조각 2~3개
        for j in range(rng.randint(2, 3)):
            cone = UsdGeom.Cone.Define(stage, f"{path}/Split_{j}")
            cone.CreateRadiusAttr(r * rng.uniform(0.35, 0.55) * u)
            ch = rng.uniform(0.15, 0.35)
            cone.CreateHeightAttr(ch * u)
            ang = 2 * math.pi * j / 3 + rng.uniform(-0.4, 0.4)
            _place_gprim(cone, u, (0.45 * r * math.cos(ang), 0.45 * r * math.sin(ang), hh + ch / 2 - 0.02))
            _bind(cone.GetPrim(), mats["stump_cut" if j % 2 else "char"])
        char = UsdGeom.Cylinder.Define(stage, f"{path}/Char")
        char.CreateRadiusAttr(r * 1.04 * u)
        char.CreateHeightAttr(hh * rng.uniform(0.5, 0.9) * u)
        _place_gprim(char, u, (0, 0, hh * 0.35))
        _bind(char.GetPrim(), mats["char"])
    if _asset_visual(stage, f"{path}/Visual", "stump", u, (r, r, hh), cyl.GetPrim(), phys) is not None:
        _hide(*[c for c in root.GetPrim().GetChildren() if c.GetName() != "Visual"])
    return root, {"type": "low" if q["kind"] == "stump_low" else "tall", "height_m": round(h, 2), "radius_m": round(r, 2)}


def _draped_disc(stage, path, rng, x, y, r, H, u, lift, bump, mat, ragged=0.2, rings=8, segs=28):
    """지면을 따라 붙인 원판 메시 (낙엽 더미 둔덕). bump = 가운데 볼록한 높이 (m). 충돌은 호출 쪽에서 붙임."""
    wob = [rng.uniform(0, 2 * math.pi) for _ in range(3)]
    pts, idx = [(x, y, _height_at(H, x, y) + lift + bump)], []
    for i in range(1, rings + 1):
        for j in range(segs):
            a = 2 * math.pi * j / segs
            rr = r * i / rings * (1 + ragged * (math.sin(3 * a + wob[0]) * 0.5 + math.sin(5 * a + wob[1]) * 0.3
                                                + math.sin(7 * a + wob[2]) * 0.2))
            px, py = x + rr * math.cos(a), y + rr * math.sin(a)
            t = i / rings
            pts.append((px, py, _height_at(H, px, py) + lift + bump * (1 - t * t)))
    for j in range(segs):
        idx += [0, 1 + j, 1 + (j + 1) % segs]
    for i in range(1, rings):
        b0, b1 = 1 + (i - 1) * segs, 1 + i * segs
        for j in range(segs):
            j1 = (j + 1) % segs
            idx += [b0 + j, b1 + j, b1 + j1, b0 + j, b1 + j1, b0 + j1]
    P = np.array(pts) * u
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(idx) // 3, 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.array(idx, np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*P.min(axis=0).tolist()), Gf.Vec3f(*P.max(axis=0).tolist())])
    _bind(mesh.GetPrim(), mat)
    return mesh


def _build_litter(stage, path, rng, q, H, u, mats, phys):
    """낙엽 더미: 지면 위 둔덕(Base, 마른 잎 색 + 무른 충돌체) + 그 위에 잎 사각형을 여러 겹·여러 각도로 쌓음(Leaves).
    둔덕 높이 h·(1 − t²) (t = 중심 거리/반경). 잎 높이 = 둔덕 + 0~LITTER_FLUFF_M (가장자리는 절반) → 푹신하게 보임."""
    x, y, r, h = q["x"], q["y"], q["r"], q["h"]
    root = UsdGeom.Xform.Define(stage, path)
    rb = 0.92 * r                                                  # 둔덕 반경: 잎(1.12r 까지 흩어짐)보다 작게 → 가장자리가 안 보임
    base = _draped_disc(stage, f"{path}/Base", rng, x, y, rb, H, u, 0.004, h, mats["humus"], ragged=0.0, rings=12, segs=40)
    # ragged=0: 잎 높이 계산(mound)과 같은 원 → 둔덕이 잎을 덮지 않음
    _collider(base.GetPrim(), "none")                              # 정적 삼각형 메시, 무른 접촉 재질
    _bind_physics(base.GetPrim(), phys)

    def mound(px, py):
        t = min(math.hypot(px - x, py - y) / rb, 1.0)
        return _height_at(H, px, py) + 0.004 + h * (1 - t * t), t

    n_leaves = int(LITTER_LEAVES_PER_M2 * math.pi * r * r)
    cell_rng = random.Random(path)                                 # 잎 종류 선택은 별도 rng
    pts, uvs = [], []
    for k in range(n_leaves):
        while True:                                                # 0.8r 밖은 점점 성기게, 1.12r 까지 흩어짐 → 둔덕 가장자리를 가림
            a, rr = rng.uniform(0, 2 * math.pi), r * 1.12 * math.sqrt(rng.random())
            if rr < 0.8 * r or rng.random() < (1.12 * r - rr) / (0.32 * r):
                break
        px, py = x + rr * math.cos(a), y + rr * math.sin(a)
        z0, t = mound(px, py)
        z = z0 + LITTER_FLUFF_M * (1 - 0.5 * t * t) * rng.random() ** 0.7   # 위쪽 겹에 더 많이
        e = 0.05                                                   # 둔덕 면 법선
        gx = (mound(px + e, py)[0] - mound(px - e, py)[0]) / (2 * e)
        gy = (mound(px, py + e)[0] - mound(px, py - e)[0]) / (2 * e)
        nrm = np.array([-gx, -gy, 1.0])
        tilt, tdir = math.radians(rng.uniform(0, LITTER_LEAF_TILT_DEG)), rng.uniform(0, 2 * math.pi)
        nrm = nrm / np.linalg.norm(nrm) + math.sin(tilt) * np.array([math.cos(tdir), math.sin(tdir), 0.0])
        nrm /= np.linalg.norm(nrm)
        e1 = np.cross(nrm, [0.0, 0.0, 1.0]) if abs(nrm[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        yaw = rng.uniform(0, 2 * math.pi)
        d1, d2 = e1 * math.cos(yaw) + e2 * math.sin(yaw), -e1 * math.sin(yaw) + e2 * math.cos(yaw)
        hs = LEAF_SIZE_M * rng.uniform(0.7, 1.3) / 2
        c = np.array([px, py, z])
        for lx, ly in ((-hs, -hs), (hs, -hs), (hs, hs), (-hs, hs)):
            pts.append(c + lx * d1 + ly * d2)
        cell = cell_rng.randrange(16)
        i, j, eps = cell % 4, cell // 4, 0.004
        uvs += [(i / 4 + eps, j / 4 + eps), ((i + 1) / 4 - eps, j / 4 + eps),
                ((i + 1) / 4 - eps, (j + 1) / 4 - eps), (i / 4 + eps, (j + 1) / 4 - eps)]
    P = np.array(pts) * u
    mesh = UsdGeom.Mesh.Define(stage, f"{path}/Leaves")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(pts) // 4, 4, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(pts), dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr([Gf.Vec3f(*P.min(axis=0).tolist()), Gf.Vec3f(*P.max(axis=0).tolist())])
    if mats.get("leaf_atlas") is not None:                         # 아틀라스: 잎 모양만 남김 (opacity 컷아웃)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec2fArray.FromNumpy(np.array(uvs, np.float32)))
        _bind(mesh.GetPrim(), mats["leaf_atlas"])
    else:                                                          # 아틀라스 없음: 단색 사각형 잎
        _bind(mesh.GetPrim(), mats["leaf"][0])
    return root, {"type": "pile", "radius_m": round(r, 2), "height_m": round(h, 3), "fluff_m": LITTER_FLUFF_M,
                  "leaves": n_leaves, "compliant": LITTER_COMPLIANT, "friction": OBJECT_FRICTION["litter"]}


def _build_ember(stage, path, rng, q, H, u, glow):
    """노출 잔불: 지름 15 cm 납작한 발광 캡슐 (create_embers.py 형상), 지면 경사에 맞춤, 충돌 없음."""
    x, y, thick = q["x"], q["y"], q["thickness"]
    r, mid = EMBER_DIAMETER_M / 2, 0.02
    z = _height_at(H, x, y)
    root = _xform(stage, path, u, (x, y, z), _tilt_deg(H, x, y), rng.uniform(-180, 180))
    cap = UsdGeom.Capsule.Define(stage, f"{path}/Disc")
    cap.CreateAxisAttr("Z")
    cap.CreateRadiusAttr(r * u)
    cap.CreateHeightAttr(mid * u)
    _place_gprim(cap, u, (0, 0, thick / 2 + 0.005), scale=(1, 1, thick / (mid + 2 * r)))
    _bind(cap.GetPrim(), glow[rng.randrange(len(glow))])
    return root, z + thick / 2


def _build_soil_cover(stage, cover_path, rng, q, H, u):
    """지중 잔불 상부 물리 낙엽·부엽토 덮개(soil_cover, RigidBody 16조각) 생성."""
    from pxr import PhysxSchema

    cover_root = UsdGeom.Xform.Define(stage, cover_path)
    cx, cy = q["x"], q["y"]
    layers = (8, 8)
    ring_r = 0.125
    idx = 0
    for layer, count in enumerate(layers):
        n_ring = count - 1
        offset = layer * math.pi / max(1, n_ring)
        for j in range(count):
            if j == 0:
                px, py = cx, cy
            else:
                ang = offset + 2.0 * math.pi * (j - 1) / n_ring
                px = cx + ring_r * math.cos(ang)
                py = cy + ring_r * math.sin(ang)
            sx = rng.uniform(0.055, 0.08)
            sy = rng.uniform(0.055, 0.08)
            sz = rng.uniform(0.025, 0.04)
            surf_z = _height_at(H, px, py)
            pz = surf_z + 0.03 + layer * 0.048 + sz * 0.5

            clod = UsdGeom.Cube.Define(stage, f"{cover_path}/clod_{idx:02d}")
            idx += 1
            clod.CreateSizeAttr(1.0 * u)
            clod.AddTranslateOp().Set(Gf.Vec3d(px * u, py * u, pz * u))
            clod.AddRotateXYZOp().Set(Gf.Vec3f(rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0), rng.uniform(0.0, 180.0)))
            clod.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
            c_val = rng.uniform(0.08, 0.20)
            clod.CreateDisplayColorAttr([(c_val * 1.15, c_val * 0.85, c_val * 0.62)])

            prim = clod.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(rng.uniform(0.03, 0.06))
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(0.3 * u)
    return cover_root


# ======================= RL 스폰 후보 =======================
def _max_filter(a, k):
    """(2k+1)² 정사각 창 최댓값 (가장자리는 창을 자름)."""
    n0, n1 = a.shape
    out = a.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            sh = np.full_like(a, -np.inf)
            sh[max(-dy, 0):n0 + min(-dy, 0), max(-dx, 0):n1 + min(-dx, 0)] = \
                a[max(dy, 0):n0 + min(dy, 0), max(dx, 0):n1 + min(dx, 0)]
            out = np.maximum(out, sh)
    return out


def _spawn_distance(xy, triangles, noise):
    """XY 변동 사각형부터 장애물 삼각형들의 수평 투영까지 최단 거리(m). 수직 면도 포함한다."""
    tri = triangles - xy
    edge = np.roll(tri, -1, axis=1) - tri
    # 사각형의 X·Y축과 삼각형의 변 법선으로 교차 검사. 한쪽이 다른 쪽 안에 있는 경우도 잡는다.
    overlap = ((tri.min(axis=1) <= noise) & (tri.max(axis=1) >= -noise)).all(axis=1)
    normal = np.stack((-edge[..., 1], edge[..., 0]), axis=-1)
    side = (normal * tri).sum(axis=-1)
    opposite = (normal * np.roll(tri, 1, axis=1)).sum(axis=-1)
    radius = noise * np.abs(normal).sum(axis=-1)
    overlap &= ((np.minimum(side, opposite) <= radius) & (np.maximum(side, opposite) >= -radius)).all(axis=1)
    if overlap.any():
        return 0.0

    # 떨어진 도형은 한쪽 꼭짓점과 반대쪽 변 사이에서 최단 거리가 나온다.
    best_sq = np.square(np.maximum(np.abs(tri) - noise, 0)).sum(axis=-1).min()
    length_sq = np.square(edge).sum(axis=-1)
    for corner in ((-noise, -noise), (-noise, noise), (noise, -noise), (noise, noise)):
        delta = corner - tri
        t = np.clip((delta * edge).sum(axis=-1) / np.maximum(length_sq, 1e-30), 0., 1.)
        best_sq = min(best_sq, np.square(delta - t[..., None] * edge).sum(axis=-1).min())
    return math.sqrt(best_sq)


def _spawn_obstacles(stage):
    """RL 내보내기와 동일한 좌표·단위로 장애물과 무른 낙엽 충돌면을 모은다."""
    cache = UsdGeom.XformCache()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    obstacles = {}
    for group in ("Rocks", "Logs", "Stumps", "Litter"):
        for obj in stage.GetPrimAtPath(f"{ROOT}/{group}").GetChildren():
            parts = []
            for prim in Usd.PrimRange(obj):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    vertices, faces = _world_collider(prim, cache, mpu)
                    parts.append(vertices[faces, :2])
            if not parts:
                raise ValueError(f"스폰 검사용 충돌체 없음: {obj.GetPath()}")
            triangles = np.concatenate(parts)
            if not len(triangles) or not np.isfinite(triangles).all():
                raise ValueError(f"잘못된 스폰 충돌면: {obj.GetPath()}")
            obstacles[obj.GetName()] = triangles
    return obstacles


def _filter_spawns(points, obstacles):
    """기존 순서를 유지해 후보를 거르고 원래 인덱스별 가장 가까운 장애물과 여유를 남긴다."""
    bounds = [(name, tri.min(axis=(0, 1)), tri.max(axis=(0, 1))) for name, tri in obstacles.items()]
    kept, checks = [], []
    for i, point in enumerate(points):
        xy = np.array([point["x"], point["y"]])
        # 경계 상자 거리순으로 검사해 이미 찾은 최단 거리보다 먼 장애물은 생략한다.
        nearby = sorted((np.linalg.norm(np.maximum(np.maximum(lo - xy, xy - hi) - SPAWN_XY_NOISE_M, 0)), name)
                        for name, lo, hi in bounds)
        distance, nearest = float("inf"), None
        for lower, name in nearby:
            if lower >= distance:
                break
            d = _spawn_distance(xy, obstacles[name], SPAWN_XY_NOISE_M)
            if d < distance:
                distance, nearest = d, name
        margin = distance - SPAWN_RADIUS_M
        keep = margin > 1e-6
        checks.append(dict(index=i, nearest=nearest, margin_m=margin, new_index=len(kept) if keep else None))
        if keep:
            kept.append(point)
    if not kept or checks[0]["new_index"] is None:
        raise ValueError("기본 스폰이 장애물과 겹칩니다. 배치를 재검토하세요.")
    return kept, checks


def _spawn_points(H, slope, xs, reach, blocked, main_spawn, rng, avoid, obstacles):
    """스폰 후보: 스폰에서 갈 수 있음(reach) ∧ 장애물·급경사(로봇 반경만큼 부풀림) 밖 ∧ 국소 경사 ≤ SPAWN_MAX_SLOPE_DEG
    ∧ 가장자리 여백 ∧ avoid 원(x, y, r: 낙엽 더미) + 로봇 반경 밖. 첫 점은 기본 스폰, 나머지는 무작위 순서로 SPAWN_MIN_DIST_M 간격 (Poisson-disc 근사)."""
    local = _max_filter(slope, int(round(SPAWN_SLOPE_R_M / GRID_M)))
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    lim = HALF_M - SPAWN_EDGE_M
    ok = reach & ~blocked & (local <= SPAWN_MAX_SLOPE_DEG) & (np.abs(X) <= lim) & (np.abs(Y) <= lim)
    for ax, ay, ar in avoid:
        ok &= np.hypot(X - ax, Y - ay) > ar + ROBOT_RADIUS_M
    iy, ix = np.nonzero(ok[::2, ::2])                              # 0.2 m 간격 후보
    cand = list(zip((iy * 2).tolist(), (ix * 2).tolist()))
    rng.shuffle(cand)
    acc = [(main_spawn[0], main_spawn[1])]
    P = np.array(acc)
    for cy, cx in cand:
        x, y = float(xs[cx]), float(xs[cy])
        if np.min(np.hypot(P[:, 0] - x, P[:, 1] - y)) >= SPAWN_MIN_DIST_M:
            acc.append((x, y))
            P = np.array(acc)
    pts = []
    for x, y in acc:
        jx, jy = _idx(x, y, len(xs))
        pts.append({"x": round(x, 2), "y": round(y, 2), "z": round(_height_at(H, x, y), 3),
                    "max_slope_deg": round(float(local[jy, jx]), 1)})
    pts, checks = _filter_spawns(pts, obstacles)
    return pts, _spawn_stats(pts, len(checks), round(float(ok.mean()), 3))


def _spawn_stats(pts, original_count, candidate_area_frac):
    """candidate_area_frac는 간격 표본 추출 전 격자 비율이다. 개수는 충돌 검사 후 기준이다."""
    cells = np.zeros((4, 4), int)                                  # 5×5 m 칸별 개수 (고르게 퍼졌는지)
    for q in pts:
        cells[min(int((q["y"] + HALF_M) // 5), 3), min(int((q["x"] + HALF_M) // 5), 3)] += 1
    return {"count": len(pts), "candidate_area_frac": candidate_area_frac,
            "per_5m_cell_min": int(cells.min()), "per_5m_cell_max": int(cells.max()),
            "excluded_count": original_count - len(pts), "spawn_radius_m": SPAWN_RADIUS_M,
            "xy_noise_m": SPAWN_XY_NOISE_M}


# ======================= RL 용 충돌 메시 내보내기 =======================
def _tri_faces(counts, indices):
    """faceVertexCounts·Indices (다각형) → 삼각형 (부채꼴 분할)."""
    tris, k = [], 0
    for c in counts:
        for j in range(1, c - 1):
            tris.append((indices[k], indices[k + j], indices[k + j + 1]))
        k += c
    return np.array(tris, np.int64).reshape(-1, 3)


def _revolve(profile, segs, axis):
    """(r, z) 단면을 축 둘레로 돌린 닫힌 메시. 단면 양 끝은 r=0 (극점). axis: "X" | "Z"."""
    ring_n = len(profile) - 2
    v = [(0.0, 0.0, profile[0][1])]
    for r, z in profile[1:-1]:
        for j in range(segs):
            a = 2 * math.pi * j / segs
            v.append((r * math.cos(a), r * math.sin(a), z))
    v.append((0.0, 0.0, profile[-1][1]))
    f, last = [], len(v) - 1
    for j in range(segs):
        f.append((0, 1 + (j + 1) % segs, 1 + j))
    for i in range(ring_n - 1):
        b0, b1 = 1 + i * segs, 1 + (i + 1) * segs
        for j in range(segs):
            j1 = (j + 1) % segs
            f += [(b0 + j, b0 + j1, b1 + j1), (b0 + j, b1 + j1, b1 + j)]
    b0 = 1 + (ring_n - 1) * segs
    for j in range(segs):
        f.append((b0 + j, b0 + (j + 1) % segs, last))
    v = np.array(v)
    if axis == "X":                                                # 로컬 Z 축 → X 축
        v = v[:, [2, 1, 0]] * np.array([1.0, 1.0, -1.0])
    return v, np.array(f, np.int64)


def _gprim_tris(prim):
    """충돌 prim 하나 → 로컬 좌표 (정점, 삼각형). 지원: Mesh, Capsule, Cylinder."""
    t = prim.GetTypeName()
    if t == "Mesh":
        m = UsdGeom.Mesh(prim)
        v = np.array(m.GetPointsAttr().Get(), np.float64)
        f = _tri_faces(m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get())
        appr = prim.GetAttribute("physics:approximation")
        if appr and appr.Get() == "convexHull":                     # PhysX 가 쓰는 모양 그대로
            try:
                from scipy.spatial import ConvexHull
                hull = ConvexHull(v)
                used = np.unique(hull.simplices)
                remap = -np.ones(len(v), np.int64)
                remap[used] = np.arange(len(used))
                v, f = v[used], remap[hull.simplices]
                c = v.mean(axis=0)                                  # 바깥쪽 감기 방향으로 맞춤
                n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
                flip = np.einsum("ij,ij->i", n, v[f[:, 0]] - c) < 0
                f[flip] = f[flip][:, [0, 2, 1]]
            except ImportError:
                pass
        return v, f
    if t == "Capsule":
        g = UsdGeom.Capsule(prim)
        r, h = g.GetRadiusAttr().Get(), g.GetHeightAttr().Get()
        prof = [(r * math.sin(a), h / 2 + r * math.cos(a)) for a in np.linspace(0, math.pi / 2, 5)]
        prof += [(r * math.sin(a), -h / 2 + r * math.cos(a)) for a in np.linspace(math.pi / 2, math.pi, 5)]
        prof = prof[::-1]
        return _revolve(prof, 16, g.GetAxisAttr().Get())
    if t == "Cylinder":
        g = UsdGeom.Cylinder(prim)
        r, h = g.GetRadiusAttr().Get(), g.GetHeightAttr().Get()
        return _revolve([(0, -h / 2), (r, -h / 2), (r, h / 2), (0, h / 2)], 24, g.GetAxisAttr().Get())
    raise RuntimeError(f"충돌 메시 내보내기: 지원 안 하는 형식 {t} ({prim.GetPath()})")


def _world_collider(prim, cache, mpu):
    v, f = _gprim_tris(prim)
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), np.float64)
    w = (np.c_[v, np.ones(len(v))] @ matrix)[:, :3] * mpu
    return w.astype(np.float32), f


def _export_collision_mesh(stage, terrain, out_path, mpu, groups=("Rocks", "Logs", "Stumps"), prim_name="CollisionMesh",
                           friction=None, compliant=None):
    """지형(terrain, None 이면 빼고) + groups 충돌체를 map 좌표(m) 메시 1개로 합쳐 저장.
    기본: 지형 + 돌·통나무·그루터기 (낙엽 더미는 groups=("Litter",) 로 따로, 무른 재질). 잔불·연기·보기용 껍질은 CollisionAPI 가 없어서 빠짐.
    Isaac Lab: TerrainImporterCfg(terrain_type="usd", usd_path=collision_mesh.usd) + 낙엽은 AssetBaseCfg(UsdFileCfg(litter_collision.usd))."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    prims = ([terrain] if terrain is not None else []) + [p for g in groups
                                                          for p in Usd.PrimRange(stage.GetPrimAtPath(f"{ROOT}/{g}"))
                                                          if p.HasAPI(UsdPhysics.CollisionAPI)]
    if not prims:
        return {"file": out_path.name, "prim_path": None, "vertices": 0, "triangles": 0, "parts": {}}
    V, F, off, per = [], [], 0, {}
    for p in prims:
        w, f = _world_collider(p, cache, mpu)
        V.append(w)
        F.append(f + off)
        off += len(w)
        grp = "terrain" if p == terrain else p.GetPath().pathString.split("/")[3].lower()
        per[grp] = per.get(grp, 0) + 1
    V, F = np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32)

    layer = Sdf.Layer.FindOrOpen(str(out_path))                    # 다시 실행해도 덮어쓰게 (CreateNew 는 있으면 실패)
    if layer is None:
        layer = Sdf.Layer.CreateNew(str(out_path))
    else:
        layer.Clear()
    out = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(out, 1.0)
    root = UsdGeom.Xform.Define(out, "/World")
    out.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(out, f"/World/{prim_name}")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr([Gf.Vec3f(*V.min(axis=0).tolist()), Gf.Vec3f(*V.max(axis=0).tolist())])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray).Set([Gf.Vec3f(0.3, 0.25, 0.2)])
    _collider(mesh.GetPrim(), "none")                              # 삼각형 메시 그대로 (정적)
    friction = friction or GROUND_FRICTION[GROUND_STATE]
    _bind_physics(mesh.GetPrim(), _physics_mat(out, "/World/Looks/" + ("PhysGround" if terrain is not None else f"Phys_{prim_name}"), *friction, compliant=compliant))
    out.GetRootLayer().Save()
    return {"file": out_path.name, "prim_path": f"/World/{prim_name}", "vertices": int(len(V)), "triangles": int(len(F)),
            "parts": per, "friction": friction, **({"compliant": compliant} if compliant else {}),
            "bounds_m": [[round(float(x), 3) for x in V.min(axis=0)], [round(float(x), 3) for x in V.max(axis=0)]]}


# ======================= 연기 (Flow) =======================
# 연기: Flow(omni.flowusd) Fire 프리셋을 연기 전용으로 바꿔 /World/PostFireSmoke 에 생성. 잔불마다 방출구 1개, 연기 양 ∝ 온도(_smoke_strength), 최대 SMOKE_MAX_SOURCES 개. semantic·depth 에 안 찍힘(RGB 전용) → 연기 YOLO 라벨은 world_gt.json 의 smoke 항목(위치·기둥 크기)으로 투영.
def _smoke_strength(temp_c):
    """연기 세기 0~1: (T − 지면 온도) / (잔불 최고 − 지면 온도). 220°C → 0.56, 380°C → 1.0."""
    return min(1.0, max(0.0, (temp_c - SMOKE_AMBIENT_C) / (EMBER_TEMP_C[1] - SMOKE_AMBIENT_C)))


def _select_smoke(sources, gt_smoke):
    """세기 SMOKE_MIN_STRENGTH 이상 중 센 순서로 SMOKE_MAX_SOURCES 개. 고른 것만 gt enabled=True."""
    if not SMOKE_ENABLED:
        return []
    idx = sorted((i for i, s in enumerate(sources) if s[3] >= SMOKE_MIN_STRENGTH), key=lambda i: -sources[i][3])
    idx = sorted(idx[:max(0, SMOKE_MAX_SOURCES)])
    for i in idx:
        gt_smoke[i]["enabled"] = True
    return [sources[i] for i in idx]


def _flow_preset():
    root = os.path.expanduser("~/isaacsim/extscache")
    hits = sorted(glob.glob(os.path.join(root, "omni.flowusd-*", "data", "presets", "Fire", "Fire.usda")))
    if not hits:
        raise FileNotFoundError(f"Fire.usda 프리셋 없음: {root}/omni.flowusd-*/data/presets/Fire/")
    return hits[-1]


def _enable_flow():
    import carb.settings
    import omni.kit.app
    mgr = omni.kit.app.get_app().get_extension_manager()
    for ext in ("omni.usd.schema.flow", "omni.flowusd"):
        if not mgr.is_extension_enabled(ext):
            mgr.set_extension_enabled_immediate(ext, True)
    s = carb.settings.get_settings()
    for key in ("/rtx/flow/enabled", "/rtx/flow/rayTracedTranslucencyEnabled",
                "/rtx/flow/rayTracedReflectionsEnabled", "/rtx/flow/pathTracingEnabled"):
        s.set(key, True)


def _set(prim_or_none, name, value):
    if prim_or_none is not None and prim_or_none.IsValid():
        a = prim_or_none.GetAttribute(name)
        if a:
            a.Set(value)


async def _create_smoke(sources):
    """Fire 프리셋 1벌(시뮬레이션·렌더) + 방출구를 잔불 수만큼. 불꽃(연료·연소) 끄고 회색 연기만."""
    import omni.kit.app
    import omni.usd
    app = omni.kit.app.get_app()
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(SMOKE_PATH).IsValid():
        stage.RemovePrim(SMOKE_PATH)
        for _ in range(3):                                         # Flow 가 삭제를 처리할 때까지 대기 (create_flow_fire.py 참고)
            await app.next_update_async()
    if not SMOKE_ENABLED or not sources:
        return
    _enable_flow()
    author_smoke(stage, sources)


def author_smoke(stage, sources):
    """빈 연기 경로에만 작성한다. 실제 렌더링 시에는 Flow 확장이 필요하다."""
    if not sources or stage.GetPrimAtPath(SMOKE_PATH):
        raise ValueError("연기 방출구가 없거나 이미 작성된 장면입니다.")
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    zup = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    src = Sdf.Layer.FindOrOpen(_flow_preset())
    if not Sdf.CopySpec(src, "/Fire", stage.GetRootLayer(), SMOKE_PATH):
        raise RuntimeError("Flow 프리셋 복사 실패")
    # 움직임 배율: Flow 는 격자 단위로 움직이므로 프리셋 격자(0.5)→SMOKE_CELL_M 비율로 중력·속도 문턱을 줄임.
    # 방출구 반경(8 cm) 비율로 줄이면 k≈0.008 → 중력 0.8 m/s² 로 약해져 기둥이 거의 안 올라감.
    k = (SMOKE_CELL_M / mpu) / PRESET_CELL
    em0 = f"{SMOKE_PATH}/flowEmitterSphere"
    sim = stage.GetPrimAtPath(f"{SMOKE_PATH}/flowSimulate")
    adv = stage.GetPrimAtPath(f"{SMOKE_PATH}/flowSimulate/advection")
    g = adv.GetAttribute("gravity").Get() * k
    adv.GetAttribute("gravity").Set(Gf.Vec3f(g[2], g[0], g[1]) if zup else g)
    _set(sim, "densityCellSize", float(SMOKE_CELL_M / mpu))
    _set(stage.GetPrimAtPath(f"{SMOKE_PATH}/flowSimulate/summaryAllocate"), "speedThreshold",
         float(stage.GetPrimAtPath(f"{SMOKE_PATH}/flowSimulate/summaryAllocate").GetAttribute("speedThreshold").Get() * k))
    _set(adv, "combustionEnabled", False)                          # 연소 끔 → 불꽃 없음
    _set(adv, "buoyancyPerSmoke", 0.5)
    _set(adv, "coolingRate", 1.0)
    _set(stage.GetPrimAtPath(f"{SMOKE_PATH}/flowSimulate/advection/smoke"), "fade", float(SMOKE_FADE))
    cmap = stage.GetPrimAtPath(f"{SMOKE_PATH}/flowOffscreen/colormap")   # 온도 색 → 모두 회색 (불꽃색 없음)
    if cmap.IsValid():
        pts = cmap.GetAttribute("rgbaPoints").Get()
        cmap.GetAttribute("rgbaPoints").Set(Vt.Vec4fArray([Gf.Vec4f(*SMOKE_GRAY, 0.6)] * len(pts)))
        _set(cmap, "colorScale", 1.0)                              # 프리셋 2.5 는 불꽃 밝기용 → 회색이 하얗게 뜸
    _set(stage.GetPrimAtPath(f"{SMOKE_PATH}/flowRender/rayMarch"), "attenuation", float(SMOKE_ATTENUATION))
    for i, (x, y, z, strength) in enumerate(sources):
        path = em0 if i == 0 else f"{SMOKE_PATH}/flowEmitterSphere_{i:02d}"
        if i:
            Sdf.CopySpec(stage.GetRootLayer(), em0, stage.GetRootLayer(), path)
        em = stage.GetPrimAtPath(path)
        _set(em, "radius", float(SMOKE_RADIUS_M / mpu))
        _set(em, "fuel", 0.0)
        _set(em, "coupleRateFuel", 0.0)
        _set(em, "smoke", float(SMOKE_DENSITY * strength))        # 온도에 비례
        _set(em, "coupleRateSmoke", 2.0)
        _set(em, "temperature", float(SMOKE_TEMP))
        _set(em, "velocity", Gf.Vec3f(0.0, 0.0, 0.0))
        p = (x / mpu, y / mpu, (z + SMOKE_RADIUS_M) / mpu)
        _set(em, "position", Gf.Vec3f(*p) if zup else Gf.Vec3f(p[0], p[2], -p[1]))
    for prim in Usd.PrimRange(stage.GetPrimAtPath(SMOKE_PATH)):    # 다른 Flow 효과와 블록 공유 안 하게 레이어 분리
        a = prim.GetAttribute("layer")
        if a:
            a.Set(SMOKE_LAYER)
    print(f"[postfire] 연기 {len(sources)}개 생성 (세기 {', '.join(f'{s[3]:.2f}' for s in sources)}) ({SMOKE_PATH}, cell {SMOKE_CELL_M * 100:.0f} cm). Play(▶) 시 피어오름. "
          f"FPS 가 떨어지면 SMOKE_ENABLED=False 또는 SMOKE_CELL_M 을 키우세요.")


# ======================= 메인 =======================
def main():
    import omni.usd

    repo = _repo()
    return generate_world(omni.usd.get_context().get_stage(), repo, repo / OUT_SUBDIR)


def generate_world(stage, repo, out_dir, label_prim=_label):
    """지정한 스테이지와 출력 경로에서 월드를 만든다. 앱 없이 검사할 때는 OpenUSD 라벨 함수를 받는다."""
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        print("[postfire] WARN: Stage up axis 가 Z 가 아님 — 좌표가 어긋날 수 있음")
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    _ASSET_FILES.clear()
    if USE_ASSET_VISUALS:
        for kind, names in VISUAL_ASSETS.items():
            found = [str(repo / DEBRIS_ASSET_DIR / n) for n in names if (repo / DEBRIS_ASSET_DIR / n).exists()]
            missing = [n for n in names if not (repo / DEBRIS_ASSET_DIR / n).exists()]
            _ASSET_FILES[kind] = found
            if missing:
                print(f"[postfire] {kind} 실사 에셋 없음 {missing} → 도형으로 표시 (convert_debris_assets.py 먼저 실행)")
    rng = random.Random(SEED)
    if stage.GetPrimAtPath(ROOT).IsValid():
        stage.RemovePrim(ROOT)
    UsdGeom.Xform.Define(stage, ROOT)
    looks = f"{ROOT}/Looks"
    UsdGeom.Scope.Define(stage, looks)
    for g in ("Embers", "Rocks", "Logs", "Stumps", "Litter"):
        UsdGeom.Xform.Define(stage, f"{ROOT}/{g}")

    # 지형 (원본 복사) · 물리 · 라벨
    terrain, H = _copy_terrain(stage, repo / SRC_USD, u)
    n = H.shape[0]
    xs = np.linspace(-HALF_M, HALF_M, n)
    slope = _slope_deg(H)[0]
    label_prim(terrain, "ground", TEMPS_C["ground"])
    phys = {"ground": _physics_mat(stage, f"{looks}/PhysGround", *GROUND_FRICTION[GROUND_STATE])}
    phys.update({k: _physics_mat(stage, f"{looks}/Phys_{k}", *v, compliant=LITTER_COMPLIANT if k == "litter" else None)
                 for k, v in OBJECT_FRICTION.items()})
    _bind_physics(terrain, phys["ground"])

    mats = {k: _preview_mat(stage, f"{looks}/{k}", c, 0.95) for k, c in COLORS.items() if not isinstance(c, list)}
    for k in ("rock", "leaf"):
        mats[k] = [_preview_mat(stage, f"{looks}/{k}{i}", c, 0.9) for i, c in enumerate(COLORS[k])]
    leaf_tex = {k: repo / DEBRIS_ASSET_DIR / LEAF_ATLAS.format(k) for k in ("color", "opacity", "roughness")}
    mats["leaf_atlas"] = None
    if USE_ASSET_VISUALS:
        if all(p.exists() for p in leaf_tex.values()):
            mats["leaf_atlas"] = _leaf_atlas_mat(stage, f"{looks}/LeafAtlas", {k: str(p) for k, p in leaf_tex.items()})
        else:
            print("[postfire] 낙엽 아틀라스 없음 → 원기둥 잎으로 표시 (convert_debris_assets.py 먼저 실행)")
    glow = [_preview_mat(stage, f"{looks}/GlowHot", (1.0, 0.45, 0.1), 0.6, (1.0, 0.45, 0.08)),
            _preview_mat(stage, f"{looks}/GlowMid", (1.0, 0.3, 0.05), 0.6, (1.0, 0.28, 0.03)),
            _preview_mat(stage, f"{looks}/GlowDeep", (0.8, 0.12, 0.02), 0.6, (0.85, 0.1, 0.01))]
    base_z = _build_section(stage, rng, xs, H, u, mats)

    # 스폰 (지형은 그대로, 가장 평평한 곳)
    sp_slope, sx, sy = _flattest_spawn(slope, xs)
    spawn = (sx, sy)

    # 배치 계획 + 통행 검사 (실패하면 다시 뽑음)
    placed, trav = None, None
    for attempt in range(LAYOUT_TRIES):
        placed, why = _plan_layout(rng, H, slope, spawn)
        if placed is None:
            print(f"[postfire] 배치 재시도 {attempt + 1}: {why}")
            continue
        trav, top, reach, blocked = _traversability(H, slope, xs, placed, spawn)
        if trav["ok"]:
            break
        print(f"[postfire] 배치 재시도 {attempt + 1}: {trav.get('reason')}")
    if placed is None:
        raise RuntimeError("배치 실패: N_PER_TYPE 을 줄이거나 PASSAGE_M·OBSTACLE_MAX_SLOPE_DEG 를 완화하세요")
    if not trav["ok"]:
        print(f"[postfire] WARN: 통행 검사 불합격 상태로 생성 — {trav.get('reason')}")

    # 생성
    gt = {"embers": [], "rocks": [], "logs": [], "stumps": [], "litter": [], "smoke": []}
    temp_rng = random.Random(SEED + 1)
    smoke_src, cnt = [], {}
    for q in placed:
        kind = q["kind"]
        grp = kind.split("_")[0]
        cnt[grp] = cnt.get(grp, 0) + 1
        k = cnt[grp] - 1
        if grp == "ember":
            name = f"Ember_{k:02d}"
            path = f"{ROOT}/Embers/{name}"
            root, ztop = _build_ember(stage, path, rng, q, H, u, glow)
            exposed_temp = temp_rng.randint(*EMBER_TEMP_C)
            is_buried = BURIED_EMBER_RATIO > 0.0 and (k % 2 == 0) and (
                (k // 2) < int(round(N_PER_TYPE * BURIED_EMBER_RATIO))
            )
            label_prim(root.GetPrim(), "exposed_ember", exposed_temp)
            if is_buried:
                buried_temp = temp_rng.randint(*BURIED_EMBER_TEMP_C)
                UsdGeom.Xform.Define(stage, f"{ROOT}/SoilCovers")
                cover_path = f"{ROOT}/SoilCovers/{name}_soil_cover"
                cover_root = _build_soil_cover(stage, cover_path, rng, q, H, u)
                # 상부 덮개는 독립 형제 그룹 아래에 두어 월드 좌표 2중 변환 및 exposed_ember 라벨 상속 충돌을 방지
                label_prim(cover_root.GetPrim(), "buried_ember_zone", buried_temp)
                gt["embers"].append({
                    "id": name,
                    "prim_path": path,
                    "cover_prim_path": cover_path,
                    "label": "buried_ember_zone",
                    "cover_label": "soil_cover",
                    "exposed_label": "exposed_ember",
                    "kind": "buried",
                    "x": round(q["x"], 3),
                    "y": round(q["y"], 3),
                    "z": round(ztop, 3),
                    "temp_c": buried_temp,
                    "exposed_temp_c": exposed_temp,
                    "radius_m": EMBER_DIAMETER_M / 2,
                    "thickness_m": round(q["thickness"], 3),
                })
                smoke_temp = buried_temp
            else:
                gt["embers"].append({
                    "id": name,
                    "prim_path": path,
                    "label": "exposed_ember",
                    "kind": "exposed",
                    "x": round(q["x"], 3),
                    "y": round(q["y"], 3),
                    "z": round(ztop, 3),
                    "temp_c": exposed_temp,
                    "radius_m": EMBER_DIAMETER_M / 2,
                    "thickness_m": round(q["thickness"], 3),
                })
                smoke_temp = exposed_temp
            strength = _smoke_strength(smoke_temp)
            smoke_src.append((q["x"], q["y"], _height_at(H, q["x"], q["y"]), strength))
            gt["smoke"].append({"id": f"Smoke_{k:02d}", "ember_id": name, "x": round(q["x"], 3), "y": round(q["y"], 3),
                                "z_base": round(_height_at(H, q["x"], q["y"]), 3), "plume_height_m": SMOKE_PLUME_M["height"],
                                "plume_radius_m": SMOKE_PLUME_M["radius"], "strength": round(strength, 3),
                                "enabled": False})
        elif grp == "rock":
            name = f"Rock_{k:02d}"
            root, info = _build_rock(stage, f"{ROOT}/Rocks/{name}", rng, q, H, u, mats, phys["rock"])
            label_prim(root.GetPrim(), "rock", TEMPS_C["rock"])
            gt["rocks"].append({"id": name, "x": round(q["x"], 3), "y": round(q["y"], 3), **info})
        elif grp == "log":
            name = f"Log_{k:02d}"
            root, info = _build_log(stage, f"{ROOT}/Logs/{name}", rng, q, H, u, mats, phys["log"])
            label_prim(root.GetPrim(), "log", TEMPS_C["log"])
            gt["logs"].append({"id": name, "x": round(q["x"], 3), "y": round(q["y"], 3), **info})
        elif grp == "stump":
            name = f"Stump_{k:02d}"
            root, info = _build_stump(stage, f"{ROOT}/Stumps/{name}", rng, q, H, u, mats, phys["stump"])
            label_prim(root.GetPrim(), "stump", TEMPS_C["stump"])
            gt["stumps"].append({"id": name, "x": round(q["x"], 3), "y": round(q["y"], 3), **info})
        else:
            name = f"Litter_{k:02d}"
            root, info = _build_litter(stage, f"{ROOT}/Litter/{name}", rng, q, H, u, mats, phys["litter"])
            label_prim(root.GetPrim(), "litter", TEMPS_C["litter"])
            gt["litter"].append({"id": name, "x": round(q["x"], 3), "y": round(q["y"], 3), **info})

    for p in DEACTIVATE_PATHS:
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid() and prim.IsActive():
            prim.SetActive(False)
            print(f"[postfire] 비활성화: {p} (복구: stage.GetPrimAtPath('{p}').SetActive(True))")

    # 출력
    smoke_src = _select_smoke(smoke_src, gt["smoke"])
    out_dir.mkdir(parents=True, exist_ok=True)
    spawn_xyz = [round(sx, 2), round(sy, 2), round(_height_at(H, sx, sy), 3)]
    stats = {"slope_mean_deg": round(float(slope.mean()), 2), "slope_max_deg": round(float(slope.max()), 2),
             "height_range_m": [round(float(H.min()), 2), round(float(H.max()), 2)]}
    meta = {"frame": "map", "unit": "m", "seed": SEED, "source": SRC_USD, "file": "terrain_height.npy",
            "origin_x": -HALF_M, "origin_y": -HALF_M, "resolution": GRID_M, "shape": list(H.shape),
            "index": "H[iy, ix], x = origin_x + ix*resolution, y = origin_y + iy*resolution", **stats,
            "section_base_z": round(base_z, 3), "spawn_xyz": spawn_xyz, "spawn_max_slope_1m_deg": round(sp_slope, 1),
            "ground_state": GROUND_STATE, "ground_friction": GROUND_FRICTION[GROUND_STATE],
            "traversability": {**trav, "slope_limit_deg": SLOPE_LIMIT_DEG, "step_ok_m": STEP_OK_M,
                               "robot_radius_m": ROBOT_RADIUS_M}}
    litter_avoid = [(q["x"], q["y"], q["r"]) for q in placed if q["kind"] == "litter_pile"]
    spawn_pts, spawn_stats = _spawn_points(H, slope, xs, reach, blocked, (sx, sy), random.Random(SEED + 2),
                                          litter_avoid, _spawn_obstacles(stage))
    np.save(out_dir / "terrain_height.npy", H.astype(np.float32))
    meta["collision_mesh"] = _export_collision_mesh(stage, terrain, out_dir / COLLISION_MESH_FILE,
                                                    UsdGeom.GetStageMetersPerUnit(stage))
    meta["litter_collision"] = _export_collision_mesh(stage, None, out_dir / LITTER_COLLISION_FILE,
                                                      UsdGeom.GetStageMetersPerUnit(stage), groups=("Litter",),
                                                      prim_name="LitterMesh", friction=OBJECT_FRICTION["litter"],
                                                      compliant=LITTER_COMPLIANT)
    meta["litter_collision"]["compliant_rand"] = LITTER_COMPLIANT_RAND
    meta["spawn_points"] = {"file": SPAWN_POINTS_FILE, **spawn_stats}
    files = {
        SPAWN_POINTS_FILE: {"frame": "map", "unit": "m", "seed": SEED, "z": "ground (지면 높이, 몸통 높이는 학습 쪽에서 더함)",
                            "base_z_hint_m": SPAWN_BASE_Z_HINT_M, "yaw": "학습 쪽에서 무작위",
                            "rules": {"max_slope_deg": SPAWN_MAX_SLOPE_DEG, "slope_radius_m": SPAWN_SLOPE_R_M,
                                      "edge_m": SPAWN_EDGE_M, "min_dist_m": SPAWN_MIN_DIST_M,
                                      "robot_radius_m": ROBOT_RADIUS_M, "step_ok_m": STEP_OK_M,
                                      "blocked_slope_deg": SLOPE_LIMIT_DEG},
                            **spawn_stats, "points": spawn_pts},
        "terrain_meta.json": meta,
        "world_gt.json": {
            "frame": "map",
            "unit": "m",
            "seed": SEED,
            "temps_c": TEMPS_C,
            "labels": ["exposed_ember", "buried_ember_zone", "soil_cover"],
            "temp_range_c": {
                "exposed_ember": list(EMBER_TEMP_C),
                "buried_ember_zone": list(BURIED_EMBER_TEMP_C),
            },
            "spawn_xyz": spawn_xyz,
            **gt,
        },
        "embers_gt.json": {
            "frame": "map",
            "unit": "m",
            "seed": SEED,
            "labels": ["exposed_ember", "buried_ember_zone", "soil_cover"],
            "temp_range_c": {
                "exposed_ember": list(EMBER_TEMP_C),
                "buried_ember_zone": list(BURIED_EMBER_TEMP_C),
            },
            "embers": gt["embers"],
        },
    }
    for name, data in files.items():
        (out_dir / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    c = {k: len(v) for k, v in gt.items()}
    print(f"[postfire] 완료 seed {SEED}: 잔불 {c['embers']} · 연기 {len(smoke_src)} · 돌 {c['rocks']} · 통나무 {c['logs']} · "
          f"그루터기 {c['stumps']} · 낙엽 {c['litter']}, 지면 {GROUND_STATE} μ={GROUND_FRICTION[GROUND_STATE]}")
    print(f"[postfire] 지형 경사 평균 {stats['slope_mean_deg']}° 최대 {stats['slope_max_deg']}°, 높이 {stats['height_range_m']} m")
    print(f"[postfire] 통행: {'OK' if trav['ok'] else 'FAIL'} 도달 가능 {trav['reachable_free_frac']}, "
          f"막힌 면적 {trav['blocked_frac']}, 지형 >{SLOPE_LIMIT_DEG:.0f}° {trav['terrain_slope_over_limit_frac']}")
    print(f"[postfire] 스폰 {spawn_xyz} (1 m 안 최대 경사 {sp_slope:.1f}°) → spot_goto.py SPAWN_XYZ = "
          f"({spawn_xyz[0]}, {spawn_xyz[1]}, {round(spawn_xyz[2] + 0.8, 2)}). 저장: {out_dir}")
    cm = meta["collision_mesh"]
    print(f"[postfire] RL 스폰 후보 {spawn_stats['count']}개 → {SPAWN_POINTS_FILE} (5 m 칸당 {spawn_stats['per_5m_cell_min']}~"
          f"{spawn_stats['per_5m_cell_max']}, 경사 ≤ {SPAWN_MAX_SLOPE_DEG:.0f}°)")
    print(f"[postfire] RL 충돌 메시 {cm['file']}: 삼각형 {cm['triangles']} · 부품 {cm['parts']} (낙엽·잔불·연기 제외)")
    lc = meta["litter_collision"]
    print(f"[postfire] RL 낙엽 무른 충돌 {lc['file']}: 더미 {lc['parts'].get('litter', 0)} · 삼각형 {lc['triangles']} · "
          f"강성 {LITTER_COMPLIANT['stiffness']:.0f} N/m 감쇠 {LITTER_COMPLIANT['damping']:.0f} N·s/m")
    return smoke_src


if __name__ == "__main__":
    _smoke_sources = main()
    asyncio.ensure_future(_create_smoke(_smoke_sources))
