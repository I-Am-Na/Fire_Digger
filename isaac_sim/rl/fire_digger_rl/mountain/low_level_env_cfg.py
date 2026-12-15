"""Phase 1~3 하위 50 Hz 산지 보행 환경 설정 (Spot + 접힌 팔/갈퀴 12-DOF, Isaac Lab 2.3.2)."""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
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

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as base_mdp
from isaaclab_assets.robots.spot import SPOT_CFG

from prepare_spot import MODEL, build

from .. import mdp as fd_postfire_mdp
from . import events_dr as m_events
from . import observations as m_obs
from . import rewards as m_rew
from . import terminations as m_term
from .terrain_mountain_cfg import make_phase1_terrain_cfg, make_phase2_3_terrain_cfg

DEFAULT_WORLD_DIR = Path(__file__).resolve().parents[3] / "postfire_world_refined"
WORLD_DIR = str(Path(os.environ.get("FIRE_DIGGER_WORLD_DIR") or DEFAULT_WORLD_DIR).expanduser().resolve())

# Spot + 접힌 팔/갈퀴(실측 40.48 kg) 기준 물리 상수
SPOT_TARGET_BASE_HEIGHT_M = 0.50
SPOT_SWING_CLEARANCE_M = 0.14
SPOT_ACTION_SCALE = 0.25


@configclass
class MountainLowLevelSceneCfg(InteractiveSceneCfg):
    """Spot + 접힌 팔/갈퀴 + 로컬 높이 스캐너(1.6×1.2 m @ 0.1 m) + 전신 접촉 센서."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=make_phase1_terrain_cfg(),
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = SPOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        attach_yaw_only=True,
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.2]),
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
class MountainCommandsCfg:
    """Spot 산지 명령 속도 분포 (depth_avoid_nav.yaml 범위 + 여유)."""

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
class MountainActionsCfg:
    joint_pos = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=SPOT_ACTION_SCALE,
        use_default_offset=True,
    )


@configclass
class MountainObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        proprio = ObsTerm(func=m_obs.current_proprioceptive_obs, params={"command_name": "base_velocity"})
        history = ObsTerm(
            func=m_obs.proprioceptive_history_obs,
            params={"history_steps": 10, "command_name": "base_velocity"},
        )
        local_scan = ObsTerm(
            func=m_obs.local_height_scan_obs,
            params={
                "sensor_name": "height_scanner",
                "mask_to_zero": False,
                "noise_std_m": 0.0,
                "dropout_prob": 0.0,
                "max_delay_steps": 0,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        privileged = ObsTerm(
            func=m_obs.privileged_critic_obs,
            params={
                "sensor_name": "height_scanner",
                "contact_sensor_name": "contact_forces",
                "foot_body_names": ".*_foot",
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class MountainRewardsCfg:
    """명세 3-2 산지 특화 보상 + 강화학습문제점.png 6대 문제 완전 해소."""

    track_lin_vel_xy = RewTerm(
        func=m_rew.track_lin_vel_xy_exp,
        weight=1.5,
        params={"std": 0.5, "command_name": "base_velocity"},
    )
    track_ang_vel_z = RewTerm(
        func=m_rew.track_ang_vel_z_exp,
        weight=0.75,
        params={"std": 0.5, "command_name": "base_velocity"},
    )
    slope_aligned_orientation = RewTerm(
        func=m_rew.slope_aligned_orientation_l2,
        weight=-0.5,  # Phase 1: -0.5 -> Phase 2~3: -2.0
        params={"sensor_name": "height_scanner", "patch_half_m": 0.30, "max_slope_deg": 25.0},
    )
    quantile_base_height = RewTerm(
        func=m_rew.quantile_base_height_l2,
        weight=-1.0,  # Phase 1: -1.0 -> Phase 2~3: -3.0
        params={
            "sensor_name": "height_scanner",
            "target_height_m": SPOT_TARGET_BASE_HEIGHT_M,
            "patch_half_m": 0.275,
            "quantile": 0.80,
        },
    )
    swing_foot_clearance = RewTerm(
        func=m_rew.swing_foot_clearance_l2,
        weight=-0.75,  # Phase 2~3: -1.5
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "sensor_name": "height_scanner",
            "target_clearance_m": SPOT_SWING_CLEARANCE_M,
        },
    )
    foot_stumble = RewTerm(
        func=m_rew.foot_stumble_penalty,
        weight=-1.0,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "horiz_to_vert_ratio": 3.0,
        },
    )
    feet_air_time = RewTerm(
        func=m_rew.feet_air_time_reward,
        weight=0.5,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "min_air_time_s": 0.25,
            "max_air_time_s": 0.45,
        },
    )
    action_rate = RewTerm(
        func=m_rew.action_rate_l2_ramped,
        weight=-0.01,
        params={"ramp_steps": 12000},
    )
    joint_acc = RewTerm(
        func=m_rew.joint_acc_l2_indexed,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "ramp_steps": 12000},
    )
    joint_torques = RewTerm(
        func=m_rew.joint_torques_l2_indexed,
        weight=-1.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "ramp_steps": 12000},
    )
    normal_lin_vel_z = RewTerm(
        func=m_rew.normal_lin_vel_z_l2,
        weight=-0.5,
        params={"ramp_steps": 12000},
    )


@configclass
class MountainTerminationsCfg:
    """월드 Z 종료 제거, 종아리(.*_lleg) 제외, 몸통(>50 N)·허벅지(>65 N)·전복(>60°)만 종료."""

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


@configclass
class MountainEventsCfg:
    """Spot + 접힌 팔/갈퀴(24.775 kg) 기준 도메인 무작위화."""

    physics_material = EventTerm(
        func=m_events.randomize_friction_and_record,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.45, 1.25),
            "dynamic_friction_range": (0.40, 1.20),
        },
    )
    add_base_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (0.0, 4.5),  # 2차 무부하(0 kg) ~ 3차 소화용수(2~3 L)+탱크·펌프·노즐 만수(4.5 kg)
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=base_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            # 후방 소화 탱크 편심 및 물 소모에 따른 CoM 이동 반영 (docs/PRD.md FR-SIM-04 정합)
            "com_range": {"x": (-0.15, 0.05), "y": (-0.03, 0.03), "z": (-0.02, 0.06)},
        },
    )
    reset_base = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.4, 0.4), "y": (-0.4, 0.4), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.3, 0.3),
                "y": (-0.2, 0.2),
                "z": (-0.1, 0.1),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.3, 0.3),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.85, 1.15), "velocity_range": (0.0, 0.0)},
    )
    reset_buffers = EventTerm(
        func=m_events.reset_episode_tracking,
        mode="reset",
    )
    push_robot = EventTerm(
        func=m_events.push_robot_and_record,
        mode="interval",
        interval_range_s=(7.0, 12.0),
        params={"velocity_range": {"x": (-0.6, 0.6), "y": (-0.6, 0.6), "z": (-0.1, 0.1)}},
    )


@configclass
class MountainCurriculumCfg:
    terrain_levels = CurrTerm(
        func=m_events.terrain_levels_mountain,
        params={"move_up_ratio": 0.80, "move_down_ratio": 0.50, "command_name": "base_velocity"},
    )


@configclass
class SpotMountainLowLevelEnvCfg(ManagerBasedRLEnvCfg):
    """공통 50 Hz 하위 산지 보행 환경 베이스 (dt=0.005 s 200 Hz, decimation=4 -> 50 Hz)."""

    scene: MountainLowLevelSceneCfg = MountainLowLevelSceneCfg(num_envs=1024, env_spacing=2.5)
    observations: MountainObservationsCfg = MountainObservationsCfg()
    actions: MountainActionsCfg = MountainActionsCfg()
    commands: MountainCommandsCfg = MountainCommandsCfg()
    rewards: MountainRewardsCfg = MountainRewardsCfg()
    terminations: MountainTerminationsCfg = MountainTerminationsCfg()
    events: MountainEventsCfg = MountainEventsCfg()
    curriculum: MountainCurriculumCfg = MountainCurriculumCfg()
    viewer = ViewerCfg(eye=(8.0, 8.0, 6.0), lookat=(0.0, 0.0, 0.0))

    # Phase 3 구동기 지연 스텝 수 (0 = 지연 없음, 2 = 1~2 스텝 지연)
    actuator_delay_max_steps: int = 0

    def __post_init__(self):
        self.decimation = 4                  # 200 Hz / 4 = 50 Hz
        self.episode_length_s = 20.0
        self.sim.dt = 0.005                  # 200 Hz
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # Spot + 접힌 팔/갈퀴 모델(spot_stowed.usda) 자동 생성 및 적용
        if not MODEL.is_file() or MODEL.stat().st_mtime < (MODEL.parent.parent / "prepare_spot.py").stat().st_mtime:
            build()
        self.scene.robot.spawn.usd_path = str(MODEL)
        self.scene.robot.init_state.pos = (0.0, 0.0, SPOT_TARGET_BASE_HEIGHT_M + 0.05)
        # 40.48 kg(팔/갈퀴 포함) 하중 대응 PD 게인 및 힙 토크 한계 보정
        self.scene.robot.actuators["spot_hip"].stiffness = 95.0
        self.scene.robot.actuators["spot_hip"].damping = 2.5
        self.scene.robot.actuators["spot_hip"].effort_limit = 80.0
        self.scene.robot.actuators["spot_knee"].stiffness = 95.0
        self.scene.robot.actuators["spot_knee"].damping = 2.5


@configclass
class SpotMountainPhase1EnvCfg(SpotMountainLowLevelEnvCfg):
    """Phase 1: 기저 경사면(0°→25°) + 노이즈만 활성, 로컬 지형 스캔 z_terrain=0 마스킹."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = make_phase1_terrain_cfg()
        self.scene.terrain.max_init_terrain_level = 1
        self.events.push_robot = None
        self.observations.policy.local_scan.params["mask_to_zero"] = True
        self.rewards.slope_aligned_orientation.weight = -0.8
        self.rewards.quantile_base_height.weight = -1.2
        self.rewards.swing_foot_clearance.weight = -0.8


@configclass
class SpotMountainPhase2EnvCfg(SpotMountainLowLevelEnvCfg):
    """Phase 2: 10단계 이산 그루터기·바위 커리큘럼, 로컬 스캔 마스킹 해제, 배 걸림·발 들기 최대 가중치."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = make_phase2_3_terrain_cfg()
        self.scene.terrain.max_init_terrain_level = 3
        self.observations.policy.local_scan.params["mask_to_zero"] = False
        self.rewards.slope_aligned_orientation.weight = -2.0
        self.rewards.quantile_base_height.weight = -3.0
        self.rewards.swing_foot_clearance.weight = -1.5
        self.rewards.action_rate.params["ramp_steps"] = 0
        self.rewards.joint_acc.params["ramp_steps"] = 0
        self.rewards.joint_torques.params["ramp_steps"] = 0
        self.rewards.normal_lin_vel_z.params["ramp_steps"] = 0


@configclass
class SpotMountainPhase3EnvCfg(SpotMountainPhase2EnvCfg):
    """Phase 3: 저마찰(0.25~1.25) + 스캔 노이즈(0.02 m)·5% 결측·1~2 스텝 지연 + 구동기 지연 강건화."""

    def __post_init__(self):
        super().__post_init__()
        self.events.physics_material.params["static_friction_range"] = (0.25, 1.25)
        self.events.physics_material.params["dynamic_friction_range"] = (0.25, 1.25)
        self.observations.policy.local_scan.params.update(
            {
                "mask_to_zero": False,
                "noise_std_m": 0.02,
                "dropout_prob": 0.05,
                "max_delay_steps": 2,
            }
        )
        self.actuator_delay_max_steps = 2


@configclass
class SpotMountainLevel7EvalEnvCfg(SpotMountainPhase3EnvCfg):
    """Phase 2/3 Cutoff 검증용 Level 7 고정 지형 평가 환경."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 128
        self.scene.terrain.terrain_generator = make_phase2_3_terrain_cfg(fixed_level=7)
        self.curriculum = None


@configclass
class SpotMountainRealPostFireEvalEnvCfg(SpotMountainPhase3EnvCfg):
    """실제 postfire_world_refined 맵(collision_mesh.usd + litter_collision.usd) 검증 환경."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="usd",
            usd_path=f"{WORLD_DIR}/collision_mesh.usd",
            env_spacing=self.scene.env_spacing,
            collision_group=-1,
            debug_vis=False,
        )
        self.scene.litter = AssetBaseCfg(
            prim_path="/World/Litter",
            collision_group=-1,
            spawn=sim_utils.UsdFileCfg(usd_path=f"{WORLD_DIR}/litter_collision.usd"),
        )
        self.events.reset_base = EventTerm(
            func=fd_postfire_mdp.reset_root_from_spawn_points,
            mode="reset",
            params={
                "world_dir": WORLD_DIR,
                "base_height_m": SPOT_TARGET_BASE_HEIGHT_M,
                "xy_noise_m": 0.2,
                "footprint_radius_m": 0.6,
                "max_slope_deg": 24.5,
                "velocity_range": {"x": (-0.2, 0.2), "y": (-0.1, 0.1), "z": (-0.05, 0.05)},
            },
        )
        self.events.push_robot = None
        self.curriculum = None
