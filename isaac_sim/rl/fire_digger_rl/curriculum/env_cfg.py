"""Spot(+접힌 팔·갈퀴) + 2~4 kg 랜덤 하중(물탱크·호스 대비) 커리큘럼 환경: 평지 → 경사 0~25° → 혼합 → 평활화 산지(지형) → 평활화 산지(장애물).
관측 235D·행동 12D 는 felipemohr/IsaacLab-Quadruped-Tasks spot_vision(model_8k.pt)과 100% 동일 (가중치 그대로 이식).
보상은 원본 spot_vision 구조를 따르되 경사에서 잘 걷는 로봇을 감점하던 항목을 지면 법선 기준으로 교체 (rewards.py 참고).
연동: fire_digger_rl/__init__.py (gym 등록), scripts/curriculum_train.py, prepare_spot.py (spot_stowed.usda).
"""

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
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as base_mdp
from isaaclab_assets.robots.spot import SPOT_CFG

from prepare_spot import MODEL, build

from .. import mdp as fd_postfire_mdp
from ..mountain import rewards as m_rew
from ..mountain import terminations as m_term
from . import rewards as c_rew
from .terrains import FLAT_TERRAIN_CFG, MIXED_TERRAIN_CFG, SLOPE_TERRAIN_CFG

DEFAULT_WORLD_DIR = Path(__file__).resolve().parents[3] / "postfire_world_refined"
WORLD_DIR = str(Path(os.environ.get("FIRE_DIGGER_WORLD_DIR") or DEFAULT_WORLD_DIR).expanduser().resolve())
# Phase 4·5: create_refined_smooth.py 로 만든 평활화 산지 맵 (2.5 cm 격자, git 제외 로컬 생성물)
SMOOTH_WORLD_DIR = str(
    Path(os.environ.get("FIRE_DIGGER_SMOOTH_WORLD_DIR") or DEFAULT_WORLD_DIR.with_name("postfire_world_refined_smooth"))
    .expanduser()
    .resolve()
)

ACTION_SCALE = 0.2  # model_8k.pt 와 동일
BASE_HEIGHT_M = 0.50
PAYLOAD_KG = (2.0, 4.0)  # 추후 물탱크·호스 하중


@configclass
class CurriculumSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=FLAT_TERRAIN_CFG,
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.36, 0.30, 0.24), roughness=0.9),
        debug_vis=False,
    )
    robot: ArticulationCfg = SPOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0], ordering="xy"),
        update_period=0.02,
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=900.0, color=(0.92, 0.92, 0.96)),
    )


@configclass
class CommandsCfg:
    base_velocity = base_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(8.0, 10.0),
        rel_standing_envs=0.05,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=base_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.8), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.8, 0.8)
        ),
    )


@configclass
class ActionsCfg:
    joint_pos = base_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=ACTION_SCALE, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """spot_vision/params/env.yaml 과 동일한 235D 순서."""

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
class RewardsCfg:
    """원본 spot_vision 가중치 기준. [수정] 표시 항목은 기존 코드에서 잘하는 로봇을 감점하던 부분."""

    track_lin_vel_xy = RewTerm(
        func=m_rew.track_lin_vel_xy_exp, weight=2.0, params={"std": 0.5, "command_name": "base_velocity"}
    )
    track_ang_vel_z = RewTerm(
        func=m_rew.track_ang_vel_z_exp, weight=1.0, params={"std": 0.5, "command_name": "base_velocity"}
    )
    # [수정] lin_vel_z_l2 / flat_orientation_l2 → 지면 법선 기준
    normal_lin_vel = RewTerm(func=c_rew.terrain_normal_lin_vel_l2, weight=-2.0)
    terrain_orientation = RewTerm(func=c_rew.terrain_orientation_l2, weight=-2.5)
    ang_vel_xy_l2 = RewTerm(func=base_mdp.ang_vel_xy_l2, weight=-0.1)
    # [수정] 이동 중 다리 자세 편차 감점 절반
    joint_deviation = RewTerm(
        func=c_rew.joint_deviation_l1_moving, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")}
    )
    undesired_contacts = RewTerm(
        func=base_mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["body", ".*_uleg"]), "threshold": 1.0},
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
        params={"contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "horiz_to_vert_ratio": 3.0},
    )
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.05)
    joint_acc = RewTerm(
        func=m_rew.joint_acc_l2_indexed,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "ramp_steps": 0},
    )
    # 보상 0: 경로 기반 커리큘럼(terrain_levels_path)용 진행 거리 누적기
    path_tracker = RewTerm(func=c_rew.path_progress_tracker, weight=1.0)
    # [수정] torque² → |τ·q̇| (2~4 kg 하중을 버티는 것 자체를 감점하지 않음)
    joint_power = RewTerm(func=c_rew.joint_power_l1, weight=-1.0e-3, params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    body_contact = DoneTerm(
        func=m_term.body_heavy_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="body"), "threshold_n": 50.0},
    )
    thigh_contact = DoneTerm(
        func=m_term.thigh_heavy_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_uleg"), "threshold_n": 65.0},
    )
    rollover = DoneTerm(func=m_term.severe_rollover, params={"cos_limit": 0.5})
    # [수정] 맵 끝 도달은 '실패'가 아니라 시간 초과와 같은 truncation (멀리 잘 걸은 로봇을 벌하지 않음)
    out_of_bounds = DoneTerm(func=base_mdp.terrain_out_of_bounds, params={"distance_buffer": 3.0}, time_out=True)


@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.45, 1.10),
            "dynamic_friction_range": (0.40, 1.00),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,  # 운동마찰 ≤ 정지마찰
        },
    )
    # 물탱크·호스 대비: 현재 무게 + U(2, 4) kg
    payload_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": PAYLOAD_KG,
            "operation": "add",
            "distribution": "uniform",
        },
    )
    # 탱크 장착 위치 불확실성 대비 무게중심 ±수 cm
    payload_com = EventTerm(
        func=base_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.03, 0.03), "z": (-0.01, 0.04)},
        },
    )
    reset_base = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {"x": (-0.2, 0.2), "y": (-0.1, 0.1), "z": (-0.05, 0.05)},
        },
    )
    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale, mode="reset", params={"position_range": (0.9, 1.1), "velocity_range": (0.0, 0.0)}
    )
    push_robot = EventTerm(
        func=base_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.4, 0.4), "y": (-0.4, 0.4)}},
    )


@configclass
class CurriculumCfg:
    # [수정] 기본 terrain_levels_vel(직선거리 기준)은 회전 명령 때문에 잘 걷는 로봇을 강등시킴 → 경로 기반
    terrain_levels = CurrTerm(func=c_rew.terrain_levels_path)


@configclass
class SpotCurriculumFlatEnvCfg(ManagerBasedRLEnvCfg):
    """Phase 1: 평지."""

    scene: CurriculumSceneCfg = CurriculumSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    viewer: ViewerCfg = ViewerCfg(eye=(3.0, 3.0, 2.0), lookat=(0.0, 0.0, 0.4), origin_type="asset_root", env_index=0, asset_name="robot")

    def __post_init__(self):
        self.decimation = 4  # 50 Hz 제어 / 200 Hz 물리
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        # [수정] 평활화 산지 맵(삼각형 128만 개) × 4096대에서 collisionStackSize 넘침 → 접촉 누락(지면 관통)으로
        #        에피소드가 0.1 s 만에 종료됐다. 필요량(~281 MB)의 약 2배로 GPU 충돌 버퍼를 확보한다.
        self.sim.physx.gpu_collision_stack_size = 2**29
        self.sim.physx.gpu_max_rigid_contact_count = 2**24
        self.sim.physx.gpu_max_rigid_patch_count = 2**22
        self.sim.physx.gpu_found_lost_pairs_capacity = 2**23
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**23
        self.sim.physx.gpu_heap_capacity = 2**27
        self.sim.physx.gpu_temp_buffer_capacity = 2**25
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.terrain.terrain_generator = FLAT_TERRAIN_CFG
        self.curriculum.terrain_levels = None  # 평지는 레벨 없음

        # 접힌 팔·갈퀴 합산 몸통 USD + 기존 40 kg급 대응 PD 게인
        if not MODEL.is_file() or MODEL.stat().st_mtime < (MODEL.parent.parent / "prepare_spot.py").stat().st_mtime:
            build()
        self.scene.robot.spawn.usd_path = str(MODEL)
        self.scene.robot.init_state.pos = (0.0, 0.0, BASE_HEIGHT_M + 0.05)
        for name in ("spot_hip", "spot_knee"):
            self.scene.robot.actuators[name].stiffness = 95.0
            self.scene.robot.actuators[name].damping = 2.5
        self.scene.robot.actuators["spot_hip"].effort_limit = 80.0


@configclass
class SpotCurriculumSlopeEnvCfg(SpotCurriculumFlatEnvCfg):
    """Phase 2: 정확한 각도의 평면 피라미드 경사 0~25° (레벨당 2.5°)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = SLOPE_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = CurrTerm(func=c_rew.terrain_levels_path)


@configclass
class SpotCurriculumMixedEnvCfg(SpotCurriculumFlatEnvCfg):
    """Phase 3: 경사+잔요철 / 굴곡 언덕 / 잔요철 혼합 (장애물 없음)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = MIXED_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 5
        self.curriculum.terrain_levels = CurrTerm(func=c_rew.terrain_levels_path)


@configclass
class SpotCurriculumSmoothTerrainEnvCfg(SpotCurriculumFlatEnvCfg):
    """Phase 4: 평활화 산지 맵(postfire_world_refined_smooth) 지형만 (돌·통나무·그루터기·낙엽 제외)."""

    world_dir: str = SMOOTH_WORLD_DIR
    with_obstacles: bool = False

    def __post_init__(self):
        super().__post_init__()
        from ..spot_vision_env_cfg import ensure_terrain_only_usd

        wdir = self.world_dir
        if not Path(wdir, "terrain_height.npy").is_file():
            raise FileNotFoundError(f"평활화 맵 없음: {wdir} (isaac_sim/create_refined_smooth.py --skip-inspection 로 생성)")
        if self.with_obstacles:
            # [수정] Spot 최대 단차 30 cm 초과 장애물(그루터기 8, 통나무 2)은 학습 메시에서 제외 → 회피는 Nav2 costmap 담당
            from .passable_mesh import ensure_passable_usd

            usd = str(ensure_passable_usd(wdir))
        else:
            usd = str(ensure_terrain_only_usd(wdir))
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground", terrain_type="usd", usd_path=usd, collision_group=-1, debug_vis=False
        )
        # [수정] 로봇(재질 미지정 → 시뮬레이션 기본 재질)이 Phase 2·3 용 'multiply' 를 쓰면, 맵 재질('average')보다
        #        우선해 실효 마찰이 0.8×로봇(정지 0.36~0.88)로 낮아진다. 맵 작성 의도대로 평균 합성을 쓴다.
        #        → 지면 정지 0.63~0.95 / 낙엽 0.53~0.85
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average", restitution_combine_mode="min", static_friction=0.8, dynamic_friction=0.7
        )
        if self.with_obstacles:
            # 낙엽: 통과 가능한 연성 충돌체 (HeightScan 대상은 지면+돌·통나무·그루터기 메시)
            self.scene.litter = AssetBaseCfg(
                prim_path="/World/Litter",
                collision_group=-1,
                spawn=sim_utils.UsdFileCfg(usd_path=f"{wdir}/litter_collision.usd"),
            )
            self.rewards.foot_stumble.weight = -1.0
        self.scene.env_spacing = 2.5
        self.curriculum.terrain_levels = None
        self.events.reset_base = EventTerm(
            func=fd_postfire_mdp.reset_root_from_spawn_points,
            mode="reset",
            params={
                "world_dir": wdir,
                "base_height_m": BASE_HEIGHT_M,
                "xy_noise_m": 0.2,
                "footprint_radius_m": 0.6,
                "max_slope_deg": 24.5,
                "velocity_range": {"x": (-0.2, 0.2), "y": (-0.1, 0.1), "z": (-0.05, 0.05)},
            },
        )
        # 맵 가장자리 도달은 실패가 아닌 truncation
        self.terminations.out_of_bounds = DoneTerm(
            func=fd_postfire_mdp.map_out_of_bounds, params={"half_size_m": 10.0, "buffer_m": 0.7}, time_out=True
        )


@configclass
class SpotCurriculumSmoothObstacleEnvCfg(SpotCurriculumSmoothTerrainEnvCfg):
    """Phase 5: 평활화 산지 맵 + 넘을 수 있는 장애물(≤30 cm: 돌 8·통나무 6) + 낙엽 2개."""

    with_obstacles: bool = True


def make_eval_cfg(cfg: SpotCurriculumFlatEnvCfg) -> SpotCurriculumFlatEnvCfg:
    """평가/영상용: 커리큘럼 이동·밀기 끔, 모든 레벨에 고르게 배치, 정지 명령 없음."""
    cfg.curriculum.terrain_levels = None
    cfg.events.push_robot = None
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    if cfg.scene.terrain.terrain_type == "generator" and cfg.scene.terrain.terrain_generator.curriculum:
        cfg.scene.terrain.max_init_terrain_level = cfg.scene.terrain.terrain_generator.num_rows - 1
    return cfg

