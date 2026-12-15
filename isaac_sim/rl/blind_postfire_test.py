"""150회 평지 정책을 PostFire 정밀 맵에서 추가 학습 없이 평가한다.
별도 훈련용 지형과 PostFire에서 평지 보상의 높이 기준을 지형 높이맵으로 옮긴다.
출발점 주변 최대 경사별로 위치와 방향을 기록하고 6구간 명령을 재사용한다.
"""
import json
import math
import random

from blind_flat_support import SUPPORT_PARAMS, load_support


def spawn_cases(world, band, count, seed):
    points = json.loads((world / "spawn_points.json").read_text())["points"]
    pool = [i for i, p in enumerate(points) if band - 1 <= p["max_slope_deg"] <= band]
    if not pool:
        raise ValueError(f"{band - 1}~{band}° 출발점 없음")
    rng = random.Random(seed + band)
    cases = []
    for i in range(count):
        if i % len(pool) == 0:
            rng.shuffle(pool)
        index = pool[i % len(pool)]
        p = points[index]
        yaw = math.atan2(-p["y"], -p["x"]) + rng.uniform(-0.25, 0.25)
        cases.append(dict(env_id=i, spawn=index, x=p["x"], y=p["y"], slope=p["max_slope_deg"],
                          yaw=yaw, vx=0., vy=0., wz=0.))
    return cases


def configure(cfg, world, *, synthetic=False):
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.managers import RewardTermCfg, TerminationTermCfg
    from isaaclab.sim import UsdFileCfg
    from isaaclab.terrains import TerrainImporterCfg
    from fire_digger_rl import mdp
    from spot_evaluation import reset_trial

    cfg.scene.terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="usd", usd_path=str(world / ("collision_mesh.usda" if synthetic else "collision_mesh.usd")),
        env_spacing=cfg.scene.env_spacing, collision_group=-1, debug_vis=False)
    if not synthetic:
        cfg.scene.litter = AssetBaseCfg(prim_path="/World/Litter", collision_group=-1,
                                    spawn=UsdFileCfg(usd_path=str(world / "litter_collision.usd")))
    cfg.events.reset_base.func = reset_trial
    cfg.events.reset_base.params = {}
    cfg.terminations.terrain_out_of_bounds = TerminationTermCfg(
        func=mdp.map_out_of_bounds, params=dict(half_size_m=10., buffer_m=0.6), time_out=True)
    meta = json.loads((world / "terrain_meta.json").read_text())
    cfg.terminations.fell_through = TerminationTermCfg(
        func=mdp.base_below, params=dict(min_z_m=meta["height_range_m"][0] - 1.))
    cfg.rewards.foot_clearance.func = mdp.terrain_foot_clearance
    cfg.rewards.foot_clearance.params["world_dir"] = str(world)
    cfg.rewards.load_support = RewardTermCfg(func=load_support, weight=1.,
                                             params=dict(SUPPORT_PARAMS, world_dir=str(world)))


def batches(base, args):
    from pxr import UsdGeom
    import omni.usd
    from spot_evaluation import prepare_trials

    # 모든 환경이 한 맵을 공유한다. 영상에서는 0번 외의 로봇만 숨긴다.
    stage = omni.usd.get_context().get_stage()
    for i in range(1, base.num_envs):
        prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot")
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()
    for band in (15, 20):
        cases = spawn_cases(args.postfire, band, base.num_envs, args.seed)
        prepare_trials(base, cases, str(args.postfire))
        label = f"step_150_slope_{band - 1}_{band}"
        (args.output / f"{label}_starts.json").write_text(json.dumps(cases, indent=2))
        yield label
