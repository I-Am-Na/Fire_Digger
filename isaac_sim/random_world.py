"""
random_world.py — 리셋마다 바뀌는 산비탈 월드 생성기

[1] 순수 numpy 부분 (Isaac Sim 없이도 동작)
    - make_terrain(seed)      : 둔덕/골 위치·위상이 매번 다른 높이맵 (국부 경사 최대 25° 보장)
    - place_objects(seed, ..) : 돌·통나무·그루터기·나무·잔불 위치 무작위 배치 (겹침 방지)
[2] Isaac Sim 부분
    - build_terrain_mesh()    : 높이맵 -> USD Mesh + 충돌
    - apply_world(seed)       : 지형 재생성 + 오브젝트 이동 (시맨틱/온도 속성 유지)
    - 사용법은 파일 맨 아래 참고 (standalone 루프 / 타임라인 STOP 콜백)
[3] Isaac Lab 강화학습용: 변형 지형 여러 장을 한 번에 까는 sub-terrain 함수 (맨 아래)

※ Isaac Sim / Isaac Lab API 이름은 버전(4.x / 5.x)에 따라 조금씩 다를 수 있으니 실제 환경에서 확인하세요.
"""
import numpy as np

SIZE = 20.0          # 20 m x 20 m
RES = 0.25           # 높이맵 해상도 (m)
MAX_SLOPE_DEG = 25.0


# ----------------------------------------------------------------------------
# [1-a] 지형: 형태는 고정, 둔덕·골의 위치와 위상만 시드로 바뀜
# ----------------------------------------------------------------------------
def _h(X, Y, p):
    g = X - p["gully_x"] - 1.6 * np.sin(Y * 0.35 + p["gully_ph"])
    h = (0.35 * np.sin(0.7 * X + p["ph1"]) * np.cos(0.55 * Y + p["ph2"])
         + 0.22 * np.sin(0.9 * X + 0.5 * Y + p["ph3"])
         - 0.75 * np.exp(-g * g / 4.5))
    for (cx, cy, a, w) in p["mounds"]:            # 둔덕(+)·오목지(-)
        h += a * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / w)
    return h


def slope_stats(Z, res=RES):
    gx, gy = np.gradient(Z, res, res)
    ang = np.degrees(np.arctan(np.hypot(gx, gy)))
    return ang.mean(), ang.max()


def make_terrain(seed, base_deg=14.4, amp=0.5, max_tries=50):
    """국부 경사가 MAX_SLOPE_DEG 이하가 될 때까지 재샘플링. (Z, X, Y, params) 반환"""
    rng = np.random.default_rng(seed)
    xs = np.arange(0, SIZE + 1e-9, RES)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    for _ in range(max_tries):
        p = {
            "ph1": rng.uniform(0, 2 * np.pi), "ph2": rng.uniform(0, 2 * np.pi),
            "ph3": rng.uniform(0, 2 * np.pi), "gully_ph": rng.uniform(0, 2 * np.pi),
            "gully_x": rng.uniform(6, 14),
            "mounds": [(rng.uniform(2, 18), rng.uniform(2, 18),
                        rng.choice([1, -1]) * rng.uniform(0.3, 0.6), rng.uniform(6, 9))
                       for _ in range(4)],
        }
        Z = np.tan(np.radians(base_deg)) * Y + amp * _h(X, Y, p)
        mean, mx = slope_stats(Z)
        if mx <= MAX_SLOPE_DEG:
            return Z, X, Y, p
    raise RuntimeError("경사 조건을 만족하는 지형을 못 찾음: amp를 줄이거나 base_deg를 낮추세요")


def height_at(Z, x, y):
    """(x, y) 위치의 지면 높이 (쌍선형 보간)"""
    i, j = x / RES, y / RES
    i0, j0 = int(np.clip(np.floor(i), 0, Z.shape[0] - 2)), int(np.clip(np.floor(j), 0, Z.shape[1] - 2))
    fi, fj = i - i0, j - j0
    return ((1 - fi) * (1 - fj) * Z[i0, j0] + fi * (1 - fj) * Z[i0 + 1, j0]
            + (1 - fi) * fj * Z[i0, j0 + 1] + fi * fj * Z[i0 + 1, j0 + 1])


# ----------------------------------------------------------------------------
# [1-b] 오브젝트 배치: 큰 것부터 놓고, 서로 최소 간격 유지
# ----------------------------------------------------------------------------
LAYOUT = {   # 종류: (개수, 반경 m, 다른 물체와 최소 간격 m)
    "ember":  (3, 0.3, 2.0),
    "tree":   (9, 0.3, 1.0),   # 나무끼리 간격은 아래 tree_spacing(5 m)으로 별도 관리
    "rock":   (2, 0.6, 1.5),
    "log":    (2, 1.6, 1.5),   # 길이 약 3 m
    "stump":  (2, 0.4, 1.5),
}


def place_objects(seed, start=(2.0, 2.0), start_clear=2.5, tree_spacing=5.0, margin=1.0, max_tries=4000):
    rng = np.random.default_rng(seed + 10_000)
    placed = []   # (kind, x, y, r, yaw)

    def ok(x, y, r, gap, kind):
        if np.hypot(x - start[0], y - start[1]) < start_clear + r:
            return False
        for (k, px, py, pr, _) in placed:
            need = tree_spacing if (k == "tree" and kind == "tree") else (r + pr + gap)
            if np.hypot(x - px, y - py) < need:
                return False
        return True

    for kind in ["ember", "tree", "log", "rock", "stump"]:   # 잔불 먼저, 그다음 자리를 많이 차지하는 나무
        n, r, gap = LAYOUT[kind]
        cnt, tries = 0, 0
        while cnt < n and tries < max_tries:
            tries += 1
            x, y = rng.uniform(margin + r, SIZE - margin - r, 2)
            if ok(x, y, r, gap, kind):
                yaw = rng.uniform(-0.4, 0.4) if kind == "log" else rng.uniform(-np.pi, np.pi)  # 통나무는 대략 등고선 방향
                placed.append((kind, x, y, r, yaw)); cnt += 1
        if cnt < n:
            print(f"[warn] {kind}: {cnt}/{n}개만 배치됨 (간격 조건이 빡빡함)")
    return placed


# ----------------------------------------------------------------------------
# [2] Isaac Sim 부분 (Isaac Sim 파이썬 환경에서만 import 가능)
# ----------------------------------------------------------------------------
TERRAIN_PATH = "/World/Terrain"

# ----------------------------------------------------------------------------
# 물리 계수 (값은 문헌 기반 '시작값'이며 튜닝 대상. 실제 측정값 아님)
# ----------------------------------------------------------------------------
PHYSICS = {
    "dt": 1.0 / 500.0,               # 물리 500 Hz (Spot 정책 예제 기준), 렌더 50 Hz
    "gravity": -9.81,
    # 지면 재질별 마찰 (static, dynamic) — 리셋마다 이 범위에서 하나를 뽑음
    "ground": {
        "dry_soil_ash":  {"static": (0.7, 0.9), "dynamic": (0.6, 0.8)},   # 마른 흙·재
        "dry_litter":    {"static": (0.5, 0.7), "dynamic": (0.4, 0.6)},   # 마른 낙엽
        "wet_litter":    {"static": (0.3, 0.45), "dynamic": (0.25, 0.4)}, # 젖은 낙엽 (가장 위험)
    },
    "ground_weights": {"dry_soil_ash": 0.4, "dry_litter": 0.4, "wet_litter": 0.2},
    "restitution": 0.0,              # 흙·낙엽은 거의 안 튐
    "combine_mode": "multiply",      # 유효 마찰 = 발 마찰 × 지면 마찰. 발 재질 마찰을 1.0으로 두면 지면 값이 그대로 적용
    "contact_offset": 0.02,          # m
    "rest_offset": 0.0,              # m
    # 오브젝트: 전부 정적 충돌체 (움직이지 않음 → 물리 비용·불안정성 최소화)
    "objects": {
        "rock":  {"static": 0.8, "dynamic": 0.7},
        "log":   {"static": 0.5, "dynamic": 0.4},     # 탄 나무 표면은 미끄러울 수 있음
        "stump": {"static": 0.6, "dynamic": 0.5},
        "tree":  {"static": 0.6, "dynamic": 0.5},
    },
}


def sample_ground_friction(seed):
    """시드별 지면 상태(마른 흙/마른 낙엽/젖은 낙엽)와 마찰 계수를 뽑음"""
    rng = np.random.default_rng(seed + 20_000)
    names = list(PHYSICS["ground_weights"])
    w = np.array([PHYSICS["ground_weights"][k] for k in names])
    name = names[rng.choice(len(names), p=w / w.sum())]
    g = PHYSICS["ground"][name]
    s = rng.uniform(*g["static"])
    d = min(rng.uniform(*g["dynamic"]), s)          # dynamic <= static 보장
    return name, s, d


def make_physics_material(stage, path, static, dynamic, restitution=PHYSICS["restitution"]):
    from pxr import UsdShade, UsdPhysics, PhysxSchema
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(static))
    api.CreateDynamicFrictionAttr(float(dynamic))
    api.CreateRestitutionAttr(float(restitution))
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr(PHYSICS["combine_mode"])
    px.CreateRestitutionCombineModeAttr("min")
    return mat


def bind_physics_material(prim, mat):
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def add_static_collider(stage, path, friction):
    """돌·통나무·그루터기·나무: RigidBody 없이 충돌만 → 정적 물체"""
    from pxr import UsdPhysics
    prim = stage.GetPrimAtPath(path)
    UsdPhysics.CollisionAPI.Apply(prim)
    if prim.IsA(__import__("pxr").UsdGeom.Mesh):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    mat = make_physics_material(stage, f"/World/PhysicsMaterials/{prim.GetName()}", friction["static"], friction["dynamic"])
    bind_physics_material(prim, mat)


def build_terrain_mesh(stage, Z):
    """높이맵 -> UsdGeom.Mesh. 이미 있으면 지우고 새로 만듦. 충돌은 triangle mesh."""
    from pxr import UsdGeom, UsdPhysics, PhysxSchema, Vt, Gf
    if stage.GetPrimAtPath(TERRAIN_PATH).IsValid():
        stage.RemovePrim(TERRAIN_PATH)
    n = Z.shape[0]
    xs = np.arange(n) * RES
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.stack([a, b, c, a, c, d], axis=1).reshape(-1)      # 사각형 -> 삼각형 2개
    mesh = UsdGeom.Mesh.Define(stage, TERRAIN_PATH)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(faces) // 3)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.tolist()))
    mesh.CreateSubdivisionSchemeAttr("none")
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")   # 지면은 triangle mesh 그대로
    col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    col.CreateContactOffsetAttr(PHYSICS["contact_offset"])
    col.CreateRestOffsetAttr(PHYSICS["rest_offset"])
    return prim


def apply_ground_material(stage, terrain_prim, seed):
    """지면 마찰을 시드별로 바꿔서 바인딩. (상태 이름, static, dynamic) 반환 → 로그에 남길 것"""
    name, s, d = sample_ground_friction(seed)
    mat = make_physics_material(stage, "/World/PhysicsMaterials/ground", s, d)
    bind_physics_material(terrain_prim, mat)
    return name, s, d


def move_prim(stage, path, x, y, z, yaw=0.0, tilt=None):
    from pxr import UsdGeom, Gf
    prim = stage.GetPrimAtPath(path)
    xf = UsdGeom.XformCommonAPI(prim)
    xf.SetTranslate(Gf.Vec3d(float(x), float(y), float(z)))
    rx, ry = (0.0, 0.0) if tilt is None else tilt
    xf.SetRotate(Gf.Vec3f(float(rx), float(ry), float(np.degrees(yaw))))


def surface_tilt_deg(Z, x, y, yaw):
    """통나무·바위처럼 지면에 눕는 물체를 경사에 맞춰 기울일 각도 (roll, pitch)"""
    e = 0.3
    dzdx = (height_at(Z, x + e, y) - height_at(Z, x - e, y)) / (2 * e)
    dzdy = (height_at(Z, x, y + e) - height_at(Z, x, y - e)) / (2 * e)
    return np.degrees(np.arctan(dzdy)), -np.degrees(np.arctan(dzdx))


def apply_world(stage, seed, prim_paths):
    """
    prim_paths 예시: {"ember": ["/World/Embers/e0", ...], "tree": [...], "rock": [...], "log": [...], "stump": [...]}
    - 오브젝트는 미리 만들어 두고 위치만 옮김 -> 시맨틱 라벨, thermal:temperature 속성이 그대로 유지됨
    - 나무·그루터기는 수직으로 세우고, 통나무·바위·잔불은 지면 경사에 맞춰 눕힘
    """
    Z, *_ = make_terrain(seed)
    terrain = build_terrain_mesh(stage, Z)
    ground_state = apply_ground_material(stage, terrain, seed)
    print(f"[world] seed={seed} ground={ground_state[0]} mu_s={ground_state[1]:.2f} mu_d={ground_state[2]:.2f}")
    objs = place_objects(seed)
    counters = {k: 0 for k in prim_paths}
    for kind, x, y, r, yaw in objs:
        if counters[kind] >= len(prim_paths[kind]):
            continue
        path = prim_paths[kind][counters[kind]]; counters[kind] += 1
        z = height_at(Z, x, y)
        tilt = None if kind in ("tree", "stump") else surface_tilt_deg(Z, x, y, yaw)
        sink = {"tree": -0.05, "stump": -0.05, "rock": -0.1, "log": 0.05, "ember": 0.0}[kind]  # 살짝 묻기
        move_prim(stage, path, x, y, z + sink, yaw, tilt)
    return Z


def setup_physics_once(stage, prim_paths):
    """처음 한 번만 호출: 물리 씬 + 오브젝트 정적 충돌체·재질 설정 (위치만 바뀌므로 매 리셋마다 할 필요 없음)"""
    from pxr import UsdPhysics, PhysxSchema, Gf
    scene_path = "/World/PhysicsScene"
    if not stage.GetPrimAtPath(scene_path).IsValid():
        scene = UsdPhysics.Scene.Define(stage, scene_path)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(abs(PHYSICS["gravity"]))
        px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateTimeStepsPerSecondAttr(int(round(1 / PHYSICS["dt"])))
    for kind in ("rock", "log", "stump", "tree"):
        for path in prim_paths.get(kind, []):
            add_static_collider(stage, path, PHYSICS["objects"][kind])
    # 잔불(ember)은 충돌 없음: 시각·시맨틱용. 로봇 보행을 방해하지 않게 함
    # Spot 발 마찰은 로봇 에셋 기본값을 쓰되, combine_mode=multiply 이므로 발 재질 마찰이 1.0인지 확인할 것


# ----------------------------------------------------------------------------
# 사용법 A (추천): standalone 스크립트 루프 — 에피소드마다 새 월드
# ----------------------------------------------------------------------------
"""
from isaacsim import SimulationApp
app = SimulationApp({"headless": False})
import omni.usd
from isaacsim.core.api import World          # 4.x: from omni.isaac.core import World
from random_world import apply_world

world = World(physics_dt=1/500, rendering_dt=1/50)
stage = omni.usd.get_context().get_stage()
# ... 여기서 Spot, 나무/돌/통나무/그루터기/잔불 프림을 미리 만들어 두기 (시맨틱 + thermal:temperature 포함)
PATHS = {"ember": [...], "tree": [...], "rock": [...], "log": [...], "stump": [...]}

for episode in range(100):
    world.stop()                              # 물리 멈춘 상태에서 지형 교체
    apply_world(stage, seed=episode, prim_paths=PATHS)
    world.reset()                             # Spot 시작 위치·정책 상태도 여기서 리셋
    for _ in range(3000):
        world.step(render=True)
"""

# ----------------------------------------------------------------------------
# 사용법 B: GUI에서 Stop 누를 때마다 새 월드 (타임라인 이벤트)
# ----------------------------------------------------------------------------
"""
import omni.timeline, omni.usd, itertools
_seed = itertools.count()
def _on_stop(e):
    apply_world(omni.usd.get_context().get_stage(), next(_seed), PATHS)
tl = omni.timeline.get_timeline_interface()
_sub = tl.get_timeline_event_stream().create_subscription_to_pop_by_type(
    int(omni.timeline.TimelineEventType.STOP), _on_stop)
# _sub 변수를 살려 둬야 구독이 유지됨. Kit 버전에 따라 이벤트 API 이름이 다를 수 있음.
"""

# ----------------------------------------------------------------------------
# [3] Isaac Lab 강화학습용: 시드만 다른 산비탈을 타일로 여러 장 깔기
# ----------------------------------------------------------------------------
"""
# 돌·통나무는 강화학습에서는 별도 물체 대신 높이맵에 '혹'으로 녹여 넣는 게 빠르고 안정적.
# 나무·잔불은 보행 학습에 불필요하므로 넣지 않음.
from isaaclab.terrains import TerrainGeneratorCfg, SubTerrainBaseCfg
import trimesh

def mountain_slope_terrain(difficulty, cfg):
    seed = int(np.random.randint(0, 1_000_000))
    scale = 0.3 + 0.7 * difficulty                     # 커리큘럼: 경사·기복 배율 0.3 -> 1.0
    Z, X, Y, _ = make_terrain(seed, base_deg=14.4 * scale, amp=0.5 * scale)
    Z = Z - Z.min()
    # 돌·통나무를 혹으로 추가 (높이 0.15~0.3 m)
    rng = np.random.default_rng(seed)
    for _ in range(4):
        cx, cy = rng.uniform(2, 18, 2)
        Z += rng.uniform(0.15, 0.3) * scale * np.exp(-((X-cx)**2 + (Y-cy)**2) / 0.3)
    # 높이맵 -> trimesh
    n = Z.shape[0]
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange(n*n).reshape(n, n)
    a, b, c, d = idx[:-1,:-1].ravel(), idx[1:,:-1].ravel(), idx[1:,1:].ravel(), idx[:-1,1:].ravel()
    faces = np.concatenate([np.stack([a,b,c],1), np.stack([a,c,d],1)])
    mesh = trimesh.Trimesh(verts, faces)
    origin = np.array([2.0, 2.0, height_at(Z, 2.0, 2.0)])   # 로봇 시작점
    return [mesh], origin

MOUNTAIN_CFG = TerrainGeneratorCfg(
    size=(20.0, 20.0), border_width=5.0, num_rows=5, num_cols=4,   # 20장, 줄 = 난이도
    curriculum=True,
    sub_terrains={"mountain": SubTerrainBaseCfg(function=mountain_slope_terrain, proportion=1.0)},
)
# 주의: 돌 혹을 더하면 국부 경사가 25°를 넘을 수 있으니 make_terrain처럼 확인 후 재샘플링 권장.
"""
