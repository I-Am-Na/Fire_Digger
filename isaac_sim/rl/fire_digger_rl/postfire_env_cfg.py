"""PostFire 지형에서 팔과 갈퀴를 고정한 Spot 보행 정책을 학습한다.
prepare_spot.py의 12축 모델과 Isaac Lab SpotFlat의 48차원 관측을 사용한다.
mdp.py에서 지면 기준 보상, 리셋, 단계별 속도와 경사를 처리한다.
기본 맵은 postfire_world_refined이며, FIRE_DIGGER_WORLD_DIR가 설정되면 지형·낙엽·스폰·평가에 그 폴더를 함께 사용한다.
"""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ViewerCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from prepare_spot import MODEL, build
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.flat_env_cfg import (
    SpotEventCfg,
    SpotFlatEnvCfg,
    SpotTerminationsCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import MySceneCfg

from . import mdp as fd_mdp

##
# 맵·로봇 상수 (값 출처를 옆에 적는다)
##

DEFAULT_WORLD_DIR = Path(__file__).resolve().parents[2] / "postfire_world_refined"  # postfire_world는 문제가 있어 사용하지 않음
WORLD_DIR = str(Path(os.environ.get("FIRE_DIGGER_WORLD_DIR") or DEFAULT_WORLD_DIR).expanduser().resolve())
TERRAIN_USD = f"{WORLD_DIR}/collision_mesh.usd"  # 지형 + 돌·통나무·그루터기, 마찰 0.8/0.7 (USD 안 재질)
LITTER_USD = f"{WORLD_DIR}/litter_collision.usd"  # 낙엽 더미 2곳, compliant 2500 N/m · 250 N·s/m, 마찰 0.6/0.5
MAP_HALF_M = 10.0  # terrain_meta.json bounds ±10 m
MAP_MIN_Z_M = -2.59  # terrain_meta.json height_range_m 최저점
GROUND_STATIC_MU = 0.8  # collision_mesh.usd PhysGround
GROUND_DYNAMIC_MU = 0.7

# 실효 마찰 = 발 마찰 × 지면 마찰 (로봇 쪽 multiply 가 지면 average 보다 우선순위가 높음)
# 확정(12-12): 젖은 지면 고려 실효 마찰 0.3~0.8 → 발 마찰 범위를 지면 값으로 나눠서 정함
EFFECTIVE_MU_RANGE = (0.3, 0.8)

# 합산 질량과 관성은 USD에 들어 있다. 아래 값은 그 주변의 추가 편차다.
COM_SHIFT_M = {"x": (-0.02, 0.02), "y": (-0.01, 0.01), "z": (-0.02, 0.02)}

BASE_HEIGHT_M = 0.55  # SPOT_CFG init_state z 0.5 + 여유 5 cm (발자국 반경 안 최고 지면 기준)
FOOTPRINT_RADIUS_M = 0.6  # Spot 몸통 길이 절반 ≈ 0.55 m

# 명령 범위: C ros2_ws/src/ember_navigation/config/depth_avoid_nav.yaml (vx -0.5~0.8, vy ±0.3, wz ±0.8)
C_VX, C_VY, C_WZ = (-0.5, 0.8), (-0.3, 0.3), (-0.8, 0.8)


def _scale(r, k):
    return (r[0] * k, r[1] * k)


# 커리큘럼 단계 (start_iter = 학습 반복 수). 1단계 저속·완경사 → 2단계 C 범위 → 3단계 C×1.2·20°
CURRICULUM_STAGES = [
    {"start_iter": 0, "lin_vel_x": (-0.3, 0.5), "lin_vel_y": (-0.2, 0.2), "ang_vel_z": (-0.5, 0.5), "max_slope_deg": 15.0},
    {"start_iter": 300, "lin_vel_x": C_VX, "lin_vel_y": C_VY, "ang_vel_z": C_WZ, "max_slope_deg": 18.0},
    {
        "start_iter": 800,
        "lin_vel_x": _scale(C_VX, 1.2),
        "lin_vel_y": _scale(C_VY, 1.2),
        "ang_vel_z": _scale(C_WZ, 1.2),
        "max_slope_deg": 20.0,
    },
]
STEPS_PER_ITERATION = 24  # agents/rsl_rl_ppo_cfg.py num_steps_per_env 와 같아야 함


##
# Scene
##


@configclass
class PostFireSceneCfg(MySceneCfg):
    """MySceneCfg + 낙엽 더미 무른 충돌체 (전역 prim → 모든 환경과 충돌)."""

    litter = AssetBaseCfg(
        prim_path="/World/Litter",
        collision_group=-1,
        spawn=sim_utils.UsdFileCfg(usd_path=LITTER_USD),
    )


##
# MDP
##


@configclass
class PostFireEventCfg(SpotEventCfg):
    """Spot 평지 랜덤화 + 마찰 범위·팔 무게·스폰 후보 리셋."""

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="body"), "com_range": COM_SHIFT_M},
    )

    def __post_init__(self):
        # 발(로봇 전체) 마찰: 실효 0.3~0.8 이 되도록 지면 마찰로 나눔
        self.physics_material.params["static_friction_range"] = (
            EFFECTIVE_MU_RANGE[0] / GROUND_STATIC_MU,
            min(1.0, EFFECTIVE_MU_RANGE[1] / GROUND_STATIC_MU),
        )
        self.physics_material.params["dynamic_friction_range"] = (
            EFFECTIVE_MU_RANGE[0] / GROUND_DYNAMIC_MU,
            min(1.0, EFFECTIVE_MU_RANGE[1] / GROUND_DYNAMIC_MU),
        )
        self.physics_material.params["make_consistent"] = True  # 동마찰 ≤ 정마찰

        self.add_base_mass.params["mass_distribution_params"] = (-2.5, 2.5)

        # 리셋: 맵 1장에 모든 환경을 스폰 후보 위로 (env_origins 무시)
        self.reset_base = EventTerm(
            func=fd_mdp.reset_root_from_spawn_points,
            mode="reset",
            params={
                "world_dir": WORLD_DIR,
                "base_height_m": BASE_HEIGHT_M,
                "xy_noise_m": 0.2,
                "footprint_radius_m": FOOTPRINT_RADIUS_M,
                "max_slope_deg": CURRICULUM_STAGES[0]["max_slope_deg"],
                # 평지 설정(±1.5 m/s, ±0.7 rad/s)은 경사·장애물 사이에서 과함 → 줄임
                "velocity_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.3, 0.3),
                    "z": (-0.2, 0.2),
                    "roll": (-0.3, 0.3),
                    "pitch": (-0.3, 0.3),
                    "yaw": (-0.5, 0.5),
                },
            },
        )


@configclass
class PostFireTerminationsCfg(SpotTerminationsCfg):
    """Spot 평지 종료 + 맵 밖(바닥 없음)·메시 뚫림 종료."""

    terrain_out_of_bounds = DoneTerm(
        func=fd_mdp.map_out_of_bounds,
        params={"half_size_m": MAP_HALF_M, "buffer_m": 0.6},
        time_out=True,  # 실패가 아니라 시간 초과처럼 다룸 (평지 설정과 같음)
    )
    fell_through = DoneTerm(func=fd_mdp.base_below, params={"min_z_m": MAP_MIN_Z_M - 1.0})


@configclass
class PostFireCurriculumCfg:
    """지형 레벨 대신 명령 속도·스폰 경사를 단계적으로 넓힘."""

    stage = CurrTerm(
        func=fd_mdp.stage_curriculum,
        params={"stages": CURRICULUM_STAGES, "steps_per_iteration": STEPS_PER_ITERATION},
    )


##
# Environment
##


@configclass
class SpotPostFireEnvCfg(SpotFlatEnvCfg):
    """Spot 험지 파인튜닝: PostFire 맵."""

    scene: PostFireSceneCfg = PostFireSceneCfg(num_envs=2048, env_spacing=2.5)
    events: PostFireEventCfg = PostFireEventCfg()
    terminations: PostFireTerminationsCfg = PostFireTerminationsCfg()
    curriculum: PostFireCurriculumCfg = PostFireCurriculumCfg()

    viewer = ViewerCfg(eye=(14.0, 14.0, 10.0), lookat=(0.0, 0.0, 0.0), origin_type="world")

    def __post_init__(self):
        super().__post_init__()

        if not MODEL.is_file() or MODEL.stat().st_mtime < (MODEL.parent.parent / "prepare_spot.py").stat().st_mtime:
            build()
        self.scene.robot.spawn.usd_path = str(MODEL)
        self.rewards.foot_clearance.func = fd_mdp.terrain_foot_clearance
        self.rewards.foot_clearance.params["world_dir"] = WORLD_DIR

        # 지형: 우리 충돌 메시 (마찰은 USD 안 재질 사용, importer 는 재질을 덮어쓰지 않음)
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="usd",
            usd_path=TERRAIN_USD,
            env_spacing=self.scene.env_spacing,
            collision_group=-1,
            debug_vis=False,
        )
        self.scene.height_scanner = None  # blind 정책 (spot_policy.pt 와 같은 48차원)

        # 명령: 1단계 값으로 시작 (커리큘럼이 바꿈), 제자리 서기 10% 유지
        r = self.commands.base_velocity.ranges
        r.lin_vel_x = CURRICULUM_STAGES[0]["lin_vel_x"]
        r.lin_vel_y = CURRICULUM_STAGES[0]["lin_vel_y"]
        r.ang_vel_z = CURRICULUM_STAGES[0]["ang_vel_z"]

        # 밀기: 평지 ±0.5 m/s 유지, 간격 그대로


@configclass
class SpotPostFireEnvCfg_PLAY(SpotPostFireEnvCfg):
    """평가·시연용: 환경 수 줄이고 최종 단계 명령, 밀기·관측 노이즈 끔."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.curriculum.stage.params["stages"] = [dict(CURRICULUM_STAGES[-1], start_iter=0)]
        self.events.push_robot = None
        self.observations.policy.enable_corruption = False
