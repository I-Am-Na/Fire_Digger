"""felipemohr/IsaacLab-Quadruped-Tasks `spot_vision` (`model_8k.pt`, 235D) 호환 환경 설정.

- Phase 1 (`FireDigger-SpotVision-Phase1-v0`):
    장애물이 없는 원래 우리 씬 (`postfire_world_refined/terrain_height.npy` 기반 `terrain_only_collision.usd`)
    에서 `spot_vision` (`model_8k.pt`) 사전학습 가중치로 바로 추가 학습.
- Phase 2 (`FireDigger-SpotVision-Phase2-v0`):
    돌·통나무·그루터기(`collision_mesh.usd`) + 낙엽(`litter_collision.usd`)이 모두 있는 실제 씬에서
    Phase 1 가중치를 이어받아 비전(HeightScan 187D) 장애물 극복 추가 학습.

관측 순서 (235D — `spot_vision/params/env.yaml`과 100% 일치):
  vel_command(3) + base_lin_vel(3) + base_ang_vel(3) + proj_gravity(3)
  + joint_pos_rel(12) + joint_vel_rel(12) + last_action(12) + height_scan(187, 1.6x1.0m @ 0.1m)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as base_mdp
from isaaclab_assets.robots.spot import SPOT_CFG

from prepare_spot import MODEL, build

from . import mdp as fd_postfire_mdp
from .mountain import events_dr as m_events
from .mountain import rewards as m_rew
from .mountain import terminations as m_term

DEFAULT_WORLD_DIR = Path(__file__).resolve().parents[2] / "postfire_world_refined"
WORLD_DIR = str(Path(os.environ.get("FIRE_DIGGER_WORLD_DIR") or DEFAULT_WORLD_DIR).expanduser().resolve())

SPOT_VISION_ACTION_SCALE = 0.2
SPOT_VISION_BASE_HEIGHT_M = 0.50


def ensure_terrain_only_usd(world_dir: str | Path = WORLD_DIR) -> Path:
    """`terrain_height.npy` + `terrain_meta.json`으로 장애물 없는 순수 지형 충돌 USD를 생성한다."""
    wdir = Path(world_dir)
    out_usd = wdir / "terrain_only_collision.usd"
    npy_path = wdir / "terrain_height.npy"
    meta_path = wdir / "terrain_meta.json"
    if out_usd.is_file() and out_usd.stat().st_mtime >= npy_path.stat().st_mtime:
        return out_usd

    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    H = np.load(str(npy_path)).astype(np.float32)  # (ny, nx) = H[iy, ix]
    ny, nx = H.shape
    ox = float(meta["origin_x"])
    oy = float(meta["origin_y"])
    res = float(meta["resolution"])
    mu_s, mu_d = meta.get("ground_friction", [0.8, 0.7])

    xs = ox + np.arange(nx, dtype=np.float32) * res
    ys = oy + np.arange(ny, dtype=np.float32) * res
    gx, gy = np.meshgrid(xs, ys, indexing="xy")  # (ny, nx)
    pts = np.ascontiguousarray(np.stack((gx, gy, H), axis=-1).reshape(-1, 3), dtype=np.float32)

    iy = np.arange(ny - 1, dtype=np.int32)[:, None]
    ix = np.arange(nx - 1, dtype=np.int32)[None, :]
    v00 = (iy * nx + ix).reshape(-1)
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1
    tris = np.ascontiguousarray(
        np.concatenate(
            (np.stack((v00, v10, v11), axis=-1), np.stack((v00, v11, v01), axis=-1)),
            axis=0,
        ).reshape(-1),
        dtype=np.int32,
    )
    counts = np.full(len(tris) // 3, 3, dtype=np.int32)

    stage = Usd.Stage.CreateNew(str(out_usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    mesh = UsdGeom.Mesh.Define(stage, "/World/TerrainOnlyMesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris))
    mesh.CreateSubdivisionSchemeAttr("none")

    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    mc = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    mc.CreateApproximationAttr("none")

    mat = UsdShade.Material.Define(stage, "/World/PhysGround")
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(float(mu_s))
    pmat.CreateDynamicFrictionAttr(float(mu_d))
    pmat.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        mat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )

    stage.GetRootLayer().Save()
    return out_usd


@configclass
class SpotVisionSceneCfg(InteractiveSceneCfg):
    """spot_vision (235D) 호환 씬: 1.6x1.0 m @ 0.1 m RayCaster(187D) + 접힌 팔/갈퀴 Spot."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="usd",
        usd_path=f"{WORLD_DIR}/terrain_only_collision.usd",
        collision_group=-1,
        debug_vis=False,
    )
    robot: ArticulationCfg = SPOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        attach_yaw_only=True,
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0], ordering="xy"),
        update_period=0.1,
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )
    light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.95)),
    )


@configclass
class SpotVisionCommandsCfg:
    base_velocity = base_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.05,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=base_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.50, 0.80),
            lin_vel_y=(-0.30, 0.30),
            ang_vel_z=(-0.80, 0.80),
        ),
    )


@configclass
class SpotVisionActionsCfg:
    """spot_vision model_8k.pt와 동일한 scale=0.2."""

    joint_pos = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=SPOT_VISION_ACTION_SCALE,
        use_default_offset=True,
    )


@configclass
class SpotVisionObservationsCfg:
    """spot_vision/params/env.yaml과 100% 동일한 235D 관측 순서."""

    @configclass
    class PolicyCfg(ObsGroup):
        vel_command = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "base_velocity"})
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel, noise=Gnoise(mean=0.0, std=0.05))
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel, noise=Gnoise(mean=0.0, std=0.05))
        proj_gravity = ObsTerm(func=base_mdp.projected_gravity, noise=Gnoise(mean=0.0, std=0.025))
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel, noise=Gnoise(mean=0.0, std=0.01))
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, noise=Gnoise(mean=0.0, std=0.5))
        last_action = ObsTerm(func=base_mdp.last_action)
        height_map = ObsTerm(
            func=base_mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Gnoise(mean=0.0, std=0.05),
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class SpotVisionRewardsCfg:
    """원본 `spot_vision/params/env.yaml` 보상 구조에 맞춘 산지 험지 보상."""

    track_lin_vel_xy = RewTerm(
        func=m_rew.track_lin_vel_xy_exp,
        weight=2.0,
        params={"std": 0.5, "command_name": "base_velocity"},
    )
    track_ang_vel_z = RewTerm(
        func=m_rew.track_ang_vel_z_exp,
        weight=1.0,
        params={"std": 0.5, "command_name": "base_velocity"},
    )
    lin_vel_z_l2 = RewTerm(func=base_mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=base_mdp.ang_vel_xy_l2, weight=-0.1)
    flat_orientation_l2 = RewTerm(func=base_mdp.flat_orientation_l2, weight=-2.5)
    joint_deviation_l1 = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    undesired_contacts = RewTerm(
        func=base_mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["body", ".*_uleg"]),
            "threshold": 1.0,
        },
    )
    feet_air_time = RewTerm(
        func=m_rew.feet_air_time_reward,
        weight=0.25,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "min_air_time_s": 0.25,
            "max_air_time_s": 0.45,
        },
    )
    feet_slide = RewTerm(
        func=base_mdp.feet_slide,
        weight=-0.025,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    foot_stumble = RewTerm(
        func=m_rew.foot_stumble_penalty,
        weight=-0.5,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "horiz_to_vert_ratio": 3.0,
        },
    )
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.05)
    joint_acc = RewTerm(
        func=m_rew.joint_acc_l2_indexed,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "ramp_steps": 0},
    )
    joint_torques = RewTerm(
        func=m_rew.joint_torques_l2_indexed,
        weight=-1.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "ramp_steps": 0},
    )


@configclass
class SpotVisionTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    body_contact = DoneTerm(
        func=m_term.body_heavy_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="body"), "threshold_n": 50.0},
    )
    thigh_contact = DoneTerm(
        func=m_term.thigh_heavy_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_uleg"), "threshold_n": 65.0},
    )
    rollover = DoneTerm(
        func=m_term.severe_rollover,
        params={"cos_limit": 0.5},
    )
    out_of_bounds = DoneTerm(
        func=fd_postfire_mdp.map_out_of_bounds,
        params={"half_size_m": 10.0, "buffer_m": 0.7},
    )


@configclass
class SpotVisionEventsCfg:
    physics_material = EventTerm(
        func=m_events.randomize_friction_and_record,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.45, 1.10),
            "dynamic_friction_range": (0.40, 1.05),
        },
    )
    add_base_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (-2.0, 2.5),
            "operation": "add",
        },
    )
    reset_base = EventTerm(
        func=fd_postfire_mdp.reset_root_from_spawn_points,
        mode="reset",
        params={
            "world_dir": WORLD_DIR,
            "base_height_m": SPOT_VISION_BASE_HEIGHT_M,
            "xy_noise_m": 0.2,
            "footprint_radius_m": 0.6,
            "max_slope_deg": 24.5,
            "velocity_range": {"x": (-0.2, 0.2), "y": (-0.1, 0.1), "z": (-0.05, 0.05)},
        },
    )
    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.9, 1.1), "velocity_range": (0.0, 0.0)},
    )


@configclass
class SpotVisionPhase1EnvCfg(ManagerBasedRLEnvCfg):
    """Phase 1: 장애물이 없는 원래 우리 씬(terrain_only_collision.usd)에서 spot_vision 추가 학습."""

    scene: SpotVisionSceneCfg = SpotVisionSceneCfg(num_envs=1024, env_spacing=2.5)
    observations: SpotVisionObservationsCfg = SpotVisionObservationsCfg()
    actions: SpotVisionActionsCfg = SpotVisionActionsCfg()
    commands: SpotVisionCommandsCfg = SpotVisionCommandsCfg()
    rewards: SpotVisionRewardsCfg = SpotVisionRewardsCfg()
    terminations: SpotVisionTerminationsCfg = SpotVisionTerminationsCfg()
    events: SpotVisionEventsCfg = SpotVisionEventsCfg()
    viewer: ViewerCfg = ViewerCfg(eye=(2.5, 2.5, 1.8), lookat=(0.0, 0.0, 0.4))

    def __post_init__(self):
        self.decimation = 4  # 50 Hz 제어 (200 Hz 물리)
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt

        # 장애물 없는 순수 지형 USD 자동 생성 및 연결
        terrain_only_usd = ensure_terrain_only_usd(WORLD_DIR)
        self.scene.terrain.usd_path = str(terrain_only_usd)

        # 접힌 팔/갈퀴 Spot 모델 및 40.48 kg 하중 대응 PD 게인
        if not MODEL.is_file() or MODEL.stat().st_mtime < (MODEL.parent.parent / "prepare_spot.py").stat().st_mtime:
            build()
        self.scene.robot.spawn.usd_path = str(MODEL)
        self.scene.robot.init_state.pos = (0.0, 0.0, SPOT_VISION_BASE_HEIGHT_M + 0.05)
        self.scene.robot.actuators["spot_hip"].stiffness = 95.0
        self.scene.robot.actuators["spot_hip"].damping = 2.5
        self.scene.robot.actuators["spot_hip"].effort_limit = 80.0
        self.scene.robot.actuators["spot_knee"].stiffness = 95.0
        self.scene.robot.actuators["spot_knee"].damping = 2.5


@configclass
class SpotVisionPhase2EnvCfg(SpotVisionPhase1EnvCfg):
    """Phase 2: 돌·통나무·그루터기(collision_mesh.usd) + 낙엽(litter_collision.usd) 포함 실제 씬 학습."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.usd_path = f"{WORLD_DIR}/collision_mesh.usd"
        self.scene.litter = AssetBaseCfg(
            prim_path="/World/Litter",
            collision_group=-1,
            spawn=sim_utils.UsdFileCfg(usd_path=f"{WORLD_DIR}/litter_collision.usd"),
        )
        self.rewards.foot_stumble.weight = -1.0
