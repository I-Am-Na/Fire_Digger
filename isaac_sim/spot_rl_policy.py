"""험지 RL 보행 정책(curriculum_phase5_best.pt) 배포 실행기 — Isaac Lab 없이 일반 Isaac Sim 장면에서 Spot 12축을 구동.
역할: 학습 환경(rl/fire_digger_rl/curriculum/env_cfg.py)과 같은 235D 관측(명령·몸체 속도·중력·관절·이전 행동·높이 스캔 187점)을
      만들어 actor MLP(235→12)를 50 Hz로 추론하고, 관절 목표 = 기본 자세 + 0.2 × 행동을 200 Hz PD(95/2.5)로 적용한다.
연동: spot_arm_excavate_bridge.py (LOCOMOTION="rl", Smooth 시작 방향과 로컬 USD 유지), rl/scripts/curriculum_train.py (체크포인트 형식), rl/prepare_spot.py (몸통 질량).
순수 함수(관측·스캔 격자·체크포인트 로드)는 Isaac 없이 test_spot_rl_policy.py 로 검증한다.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np

# ── 학습 환경과 반드시 같아야 하는 값 (rl/fire_digger_rl/curriculum/env_cfg.py) ──
OBS_DIM = 235
ACT_DIM = 12
ACTION_SCALE = 0.2                      # JointPositionActionCfg scale, use_default_offset=True
PHYSICS_DT = 0.005                      # sim.dt (200 Hz)
DECIMATION = 4                          # 50 Hz 정책
SCAN_RESOLUTION_M = 0.1                 # GridPatternCfg(resolution=0.1, size=[1.6, 1.0], ordering="xy")
SCAN_SIZE_M = (1.6, 1.0)
SCAN_HEIGHT_OFFSET_M = 0.5              # isaaclab mdp.height_scan offset
SCAN_CLIP = (-1.0, 1.0)
PD_STIFFNESS = 95.0                     # actuators spot_hip / spot_knee
PD_DAMPING = 2.5
HIP_EFFORT_LIMIT = 80.0                 # spot_hip effort_limit (.*_h[xy])
CMD_RANGES = ((-0.5, 0.8), (-0.3, 0.3), (-0.8, 0.8))  # lin_vel_x, lin_vel_y, ang_vel_z
PAYLOAD_KG_RANGE = (2.0, 4.0)           # 학습 시 몸통 추가 하중 DR 범위
# isaaclab_assets SPOT_CFG.init_state.joint_pos (정규식 → 기본 관절각 rad)
DEFAULT_JOINT_POS = (
    ("fl_hx", 0.1), ("fr_hx", -0.1), ("hl_hx", 0.1), ("hr_hx", -0.1),
    ("fl_hy", 0.9), ("fr_hy", 0.9), ("hl_hy", 1.1), ("hr_hy", 1.1),
    ("fl_kn", -1.5), ("fr_kn", -1.5), ("hl_kn", -1.5), ("hr_kn", -1.5),
)

# 배포 설정
DEPLOY_PAYLOAD_KG = 3.0                 # 학습 하중 범위 중앙값 (분포 밖 0 kg 회피)
SCAN_IGNORE_PATH_KEYS = (               # 학습 RayCaster 는 /World/ground(지면·돌·통나무)만 봄 → 나머지 무시
    "/World/Spot", "/World/RakePhysicsCollider", "SoilCovers", "soil_cover", "Litter", "litter",
)
SCAN_RAY_TOP_M = 8.0
SCAN_RAY_LEN_M = 20.0


# ───────────────────────── 순수 함수 (Isaac 비의존) ─────────────────────────
def scan_grid_offsets() -> np.ndarray:
    """몸체 yaw 기준 스캔 격자 (187, 2). isaaclab grid_pattern(ordering="xy") 과 같은 순서: x 가 가장 빠르게 변함."""
    x = np.arange(-SCAN_SIZE_M[0] / 2, SCAN_SIZE_M[0] / 2 + 1e-9, SCAN_RESOLUTION_M)
    y = np.arange(-SCAN_SIZE_M[1] / 2, SCAN_SIZE_M[1] / 2 + 1e-9, SCAN_RESOLUTION_M)
    gx, gy = np.meshgrid(x, y, indexing="xy")
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


SCAN_OFFSETS = scan_grid_offsets()
SCAN_DIM = SCAN_OFFSETS.shape[0]
assert OBS_DIM == 3 + 3 + 3 + 3 + 3 * ACT_DIM + SCAN_DIM, "관측 차원 불일치"


def scan_world_xy(body_xy: tuple[float, float], yaw: float) -> np.ndarray:
    """스캔 지점의 월드 xy (187, 2). RayCaster ray_alignment="yaw" (roll·pitch 무시)."""
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return SCAN_OFFSETS @ rot.T + np.asarray(body_xy, dtype=np.float64)


def height_scan_obs(body_z: float, ground_z: np.ndarray) -> np.ndarray:
    """isaaclab mdp.height_scan: 센서 z − 지면 z − 0.5, clip ±1. 지면 조회 실패(nan)는 무한대 미스와 같게 −1."""
    h = body_z - np.asarray(ground_z, dtype=np.float64) - SCAN_HEIGHT_OFFSET_M
    h = np.where(np.isfinite(h), h, SCAN_CLIP[0])
    return np.clip(h, *SCAN_CLIP).astype(np.float32)


def quat_wxyz_to_rot(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_from_quat_wxyz(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def clamp_command(cmd) -> np.ndarray:
    return np.array([min(hi, max(lo, float(v))) for v, (lo, hi) in zip(cmd, CMD_RANGES)], dtype=np.float32)


def build_observation(
    command, lin_vel_w, ang_vel_w, quat_wxyz, joint_pos_rel, joint_vel, last_action, scan
) -> np.ndarray:
    """env_cfg.ObservationsCfg.PolicyCfg 순서 그대로 235D 관측을 만든다 (속도·중력은 몸체 좌표)."""
    r_bi = quat_wxyz_to_rot(quat_wxyz).T
    obs = np.concatenate([
        clamp_command(command),
        r_bi @ np.asarray(lin_vel_w, dtype=np.float64),
        r_bi @ np.asarray(ang_vel_w, dtype=np.float64),
        r_bi @ np.array([0.0, 0.0, -1.0]),
        np.asarray(joint_pos_rel, dtype=np.float64),
        np.asarray(joint_vel, dtype=np.float64),
        np.asarray(last_action, dtype=np.float64),
        np.asarray(scan, dtype=np.float64),
    ]).astype(np.float32)
    if obs.shape != (OBS_DIM,):
        raise ValueError(f"관측 차원 {obs.shape} != ({OBS_DIM},)")
    return obs


def default_joint_pos(dof_names) -> np.ndarray:
    """관절 이름 순서대로 학습 기본 자세 배열을 만든다 (이름이 다르면 즉시 실패)."""
    table = dict(DEFAULT_JOINT_POS)
    missing = [n for n in dof_names if n not in table]
    if missing or len(dof_names) != ACT_DIM:
        raise ValueError(f"Spot 다리 관절 이름 불일치: dof={list(dof_names)}, missing={missing}")
    return np.array([table[n] for n in dof_names], dtype=np.float32)


def load_actor(path: str | Path, device: str = "cpu"):
    """curriculum_train.py 체크포인트({'model_state_dict': actor.*, critic.*, std})에서 결정적 actor MLP 를 만든다."""
    import torch
    import torch.nn as nn

    actor = nn.Sequential(
        nn.Linear(OBS_DIM, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(), nn.Linear(128, ACT_DIM),
    ).to(device)
    data = torch.load(str(path), map_location=device, weights_only=False)
    sd = data.get("model_state_dict", data) if isinstance(data, dict) else data
    actor.load_state_dict({k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")}, strict=True)
    actor.eval()
    meta = {k: data.get(k) for k in ("iter", "phase")} if isinstance(data, dict) else {}
    return actor, meta


def find_file(candidates) -> Optional[Path]:
    return next((Path(p).expanduser() for p in candidates if p and Path(p).expanduser().is_file()), None)


# ───────────────────────── Isaac Sim 실행기 ─────────────────────────
class SpotRLLocomotion:
    """SpotFlatTerrainPolicy 와 같은 인터페이스(initialize / post_reset / forward / robot / default_pos)의 험지 RL 보행기.

    로봇 USD·관절 순서는 학습과 같은 Isaac 5.1 spot.usd (SpotFlatTerrainPolicy 가 스폰)를 쓰고,
    PD 게인·몸통 질량·관측·정책만 학습 환경 값으로 바꾼다.
    """

    def __init__(
        self,
        prim_path: str,
        position,
        checkpoint: str | Path,
        ground_z_many: Callable[[np.ndarray], np.ndarray],
        stowed_usd: Optional[str | Path] = None,
        name: str = "Spot",
        orientation=None,
        usd_path: Optional[str] = None,
    ) -> None:
        from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy

        # 스폰·관절 구성만 재사용 (내장 48D 정책은 쓰지 않음)
        self._base = SpotFlatTerrainPolicy(prim_path=prim_path, name=name, position=np.array(position),
                                           orientation=orientation, usd_path=usd_path)
        self.robot = self._base.robot
        self.prim_path = prim_path
        self.actor, meta = load_actor(checkpoint)
        self.ground_z_many = ground_z_many
        self.stowed_usd = stowed_usd
        self.default_pos = np.zeros(ACT_DIM, dtype=np.float32)
        self.action = np.zeros(ACT_DIM, dtype=np.float32)
        self.last_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._counter = 0
        self._apply_body_mass()
        print(f"[spot_rl] 정책 로드: {checkpoint} (iter={meta.get('iter')}, phase={meta.get('phase')})", flush=True)

    # 몸통 질량: 접힌 팔·갈퀴 합산(spot_stowed.usda) + 학습 하중 중앙값
    def _apply_body_mass(self) -> None:
        import omni.usd
        from pxr import Usd, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        body = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(self.prim_path)) if p.GetName() == "body"), None)
        if body is None:
            print("[spot_rl] body 프림 없음 → 질량 보정 생략", flush=True)
            return
        src = None
        if self.stowed_usd and Path(self.stowed_usd).is_file():
            src_stage = Usd.Stage.Open(str(self.stowed_usd))
            src = UsdPhysics.MassAPI(src_stage.GetPrimAtPath("/spot/body"))
        dst = UsdPhysics.MassAPI.Apply(body)
        if src is not None and src.GetMassAttr().Get():
            mass = float(src.GetMassAttr().Get())
            dst.CreateCenterOfMassAttr().Set(src.GetCenterOfMassAttr().Get())
            dst.CreateDiagonalInertiaAttr().Set(src.GetDiagonalInertiaAttr().Get())
            dst.CreatePrincipalAxesAttr().Set(src.GetPrincipalAxesAttr().Get())
        else:
            mass = float(dst.GetMassAttr().Get() or 0.0)
            print("[spot_rl] spot_stowed.usda 없음 → 팔·갈퀴 합산 질량 없이 진행 (rl/prepare_spot.py 실행 권장)", flush=True)
        if mass > 0.0:
            dst.CreateMassAttr().Set(mass + DEPLOY_PAYLOAD_KG)
            print(f"[spot_rl] 몸통 질량 {mass:.2f} + 하중 {DEPLOY_PAYLOAD_KG:.1f} kg 적용", flush=True)

    def initialize(self) -> None:
        self._base.initialize()
        names = list(self.robot.dof_names)
        self.default_pos = default_joint_pos(names)
        ctrl = self.robot.get_articulation_controller()
        ctrl.set_gains(kps=np.full(ACT_DIM, PD_STIFFNESS), kds=np.full(ACT_DIM, PD_DAMPING))
        try:
            efforts = ctrl.get_max_efforts() if hasattr(ctrl, "get_max_efforts") else None
            if efforts is not None:
                efforts = np.asarray(efforts, dtype=np.float32).reshape(-1).copy()
                for i, n in enumerate(names):
                    if n.endswith("_hx") or n.endswith("_hy"):
                        efforts[i] = HIP_EFFORT_LIMIT
                ctrl.set_max_efforts(efforts)
        except Exception as exc:  # noqa: BLE001
            print(f"[spot_rl] 토크 한계 설정 생략: {exc}", flush=True)
        print(f"[spot_rl] 초기화: dof={names}, PD={PD_STIFFNESS}/{PD_DAMPING}", flush=True)

    def post_reset(self) -> None:
        self._base.post_reset()
        self.action[:] = 0.0
        self.last_action[:] = 0.0
        self._counter = 0

    def _observation(self, command) -> np.ndarray:
        pos, quat = self.robot.get_world_pose()
        yaw = yaw_from_quat_wxyz(quat)
        ground = self.ground_z_many(scan_world_xy((float(pos[0]), float(pos[1])), yaw))
        return build_observation(
            command,
            self.robot.get_linear_velocity(),
            self.robot.get_angular_velocity(),
            quat,
            np.asarray(self.robot.get_joint_positions()) - self.default_pos,
            self.robot.get_joint_velocities(),
            self.last_action,
            height_scan_obs(float(pos[2]), ground),
        )

    def forward(self, dt: float, command) -> None:
        import torch
        from isaacsim.core.utils.types import ArticulationAction

        if self._counter % DECIMATION == 0:
            obs = self._observation(command)
            with torch.no_grad():
                self.action = self.actor(torch.from_numpy(obs).view(1, -1)).view(-1).numpy().astype(np.float32)
            self.last_action = self.action.copy()
        self.robot.apply_action(ArticulationAction(joint_positions=self.default_pos + ACTION_SCALE * self.action))
        self._counter += 1


def make_ground_z_many(raycast_z: Callable[[float, float], Optional[float]],
                       heightmap_z: Callable[[float, float], Optional[float]]) -> Callable[[np.ndarray], np.ndarray]:
    """스캔 지점 배열 → 지면 z 배열. 레이캐스트 우선, 실패 시 높이맵, 둘 다 실패면 nan(→ 관측 −1)."""
    def _fn(xy: np.ndarray) -> np.ndarray:
        out = np.full(len(xy), np.nan)
        for i, (x, y) in enumerate(xy):
            z = raycast_z(float(x), float(y))
            if z is None:
                z = heightmap_z(float(x), float(y))
            if z is not None:
                out[i] = z
        return out
    return _fn
