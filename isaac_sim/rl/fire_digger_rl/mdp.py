"""PostFire 험지 Spot 학습용 MDP 함수: 스폰 후보 리셋, 맵 밖·추락 종료, 단계 커리큘럼.
입력: isaac_sim/postfire_world_refined/{spawn_points.json, terrain_height.npy, terrain_meta.json} (create_postfire_world.py 출력).
모든 환경이 맵 1장(20×20 m, map 좌표 m)을 같이 쓰므로 env_origins 를 무시하고 world 절대 좌표로 놓는다.
발 높이와 주변 지지면 경사는 지형 높이맵을 쌍선형 보간하여 계산한다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# 커리큘럼이 바꾸는 스폰 경사 상한을 env 에 저장하는 속성 이름
SLOPE_ATTR = "fd_max_slope_deg"

_SPAWN_CACHE: dict = {}


def _load_spawn_table(world_dir: str, footprint_radius_m: float, device) -> dict:
    """스폰 후보를 읽고, 점마다 발자국 반경 안 지면 최고 높이를 미리 계산한다 (경사면에서 발이 묻히지 않게)."""
    key = (world_dir, round(footprint_radius_m, 3), str(device))
    if key in _SPAWN_CACHE:
        return _SPAWN_CACHE[key]

    d = Path(world_dir)
    pts = json.loads((d / "spawn_points.json").read_text())["points"]
    meta = json.loads((d / "terrain_meta.json").read_text())
    H = np.load(d / meta["file"])  # H[iy, ix]
    ox, oy, res = meta["origin_x"], meta["origin_y"], meta["resolution"]
    ny, nx = H.shape
    r_cells = int(math.ceil(footprint_radius_m / res))
    dy, dx = np.mgrid[-r_cells : r_cells + 1, -r_cells : r_cells + 1]
    disk = (dx**2 + dy**2) * res * res <= footprint_radius_m**2

    xy, z_top, slope = [], [], []
    for p in pts:
        ix, iy = int(round((p["x"] - ox) / res)), int(round((p["y"] - oy) / res))
        yy, xx = np.clip(iy + dy[disk], 0, ny - 1), np.clip(ix + dx[disk], 0, nx - 1)
        xy.append((p["x"], p["y"]))
        z_top.append(max(float(H[yy, xx].max()), p["z"]))
        slope.append(p["max_slope_deg"])

    table = {
        "height": torch.as_tensor(H, device=device, dtype=torch.float32),
        "origin": torch.tensor([ox, oy], device=device, dtype=torch.float32),
        "resolution": res,
        "xy": torch.tensor(xy, dtype=torch.float32, device=device),
        "z_top": torch.tensor(z_top, dtype=torch.float32, device=device),
        "slope": torch.tensor(slope, dtype=torch.float32, device=device),
    }
    _SPAWN_CACHE[key] = table
    print(f"[fire_digger_rl] 스폰 후보 {len(pts)}개 로드 ({world_dir})")
    return table


def ground_height(env, xy, world_dir):
    """월드 좌표 (환경, 표본, xy)에서 지형 높이를 조회한다."""
    if not hasattr(env, "fd_ground"):
        env.fd_ground = _load_spawn_table(world_dir, 0.8, env.device)
    table = env.fd_ground
    height = table["height"]
    ny, nx = height.shape
    grid = (xy - table["origin"]) / table["resolution"]
    grid[..., 0] *= 2 / (nx - 1)
    grid[..., 1] *= 2 / (ny - 1)
    return torch.nn.functional.grid_sample(
        height[None, None], (grid - 1)[None], padding_mode="border", align_corners=True
    )[0, 0]


def terrain_foot_clearance(env, asset_cfg, target_height, std, tanh_mult, world_dir, high_scale=1.0):
    """각 발 아래의 지면을 기준으로 목표 높이 편차를 감점한다."""
    data = env.scene[asset_cfg.name].data
    feet = data.body_pos_w[:, asset_cfg.body_ids]
    ground = ground_height(env, feet[..., :2], world_dir)
    speed = torch.linalg.vector_norm(data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    delta = feet[..., 2] - ground - target_height
    squared = delta.square()
    error = torch.where(delta > 0, high_scale * squared, squared) * torch.tanh(tanh_mult * speed)
    return torch.exp(-error.sum(dim=1) / std)


def reset_root_from_spawn_points(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    world_dir: str,
    base_height_m: float,
    xy_noise_m: float,
    footprint_radius_m: float,
    max_slope_deg: float,
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """spawn_points.json 후보 중 경사 상한 이하에서 무작위로 골라 몸통을 놓는다 (yaw 무작위, world 절대 좌표)."""
    asset: Articulation = env.scene[asset_cfg.name]
    table = _load_spawn_table(world_dir, footprint_radius_m + xy_noise_m, env.device)
    n = len(env_ids)

    limit = getattr(env, SLOPE_ATTR, max_slope_deg)
    ok = torch.nonzero(table["slope"] <= limit).squeeze(-1)
    if ok.numel() == 0:
        ok = torch.arange(table["slope"].numel(), device=env.device)
    pick = ok[torch.randint(0, ok.numel(), (n,), device=env.device)]

    pos = torch.zeros(n, 3, device=env.device)
    pos[:, :2] = table["xy"][pick] + math_utils.sample_uniform(-xy_noise_m, xy_noise_m, (n, 2), env.device)
    pos[:, 2] = table["z_top"][pick] + base_height_m
    yaw = math_utils.sample_uniform(-math.pi, math.pi, (n,), env.device)
    zeros = torch.zeros_like(yaw)
    quat = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)  # (w, x, y, z)

    keys = ["x", "y", "z", "roll", "pitch", "yaw"]
    rng = torch.tensor([velocity_range.get(k, (0.0, 0.0)) for k in keys], device=env.device)
    vel = math_utils.sample_uniform(rng[:, 0], rng[:, 1], (n, 6), env.device)

    asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(vel, env_ids=env_ids)


def map_out_of_bounds(
    env: ManagerBasedRLEnv,
    half_size_m: float,
    buffer_m: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """몸통이 맵 가장자리(±half_size_m)에서 buffer_m 안으로 들어오면 종료. 맵 밖은 바닥이 없다."""
    pos = env.scene[asset_cfg.name].data.root_pos_w
    lim = half_size_m - buffer_m
    return (pos[:, 0].abs() > lim) | (pos[:, 1].abs() > lim)


def base_below(
    env: ManagerBasedRLEnv, min_z_m: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """몸통이 지형 최저점보다 아래로 떨어지면(메시 뚫림) 종료."""
    return env.scene[asset_cfg.name].data.root_pos_w[:, 2] < min_z_m


def stage_curriculum(
    env: ManagerBasedRLEnv,
    env_ids,
    stages: list[dict],
    steps_per_iteration: int,
    command_name: str = "base_velocity",
) -> dict[str, float]:
    """학습 반복 수(iteration)에 따라 명령 속도 범위·스폰 경사 상한을 단계별로 넓힌다.

    stages: [{"start_iter", "lin_vel_x", "lin_vel_y", "ang_vel_z", "max_slope_deg"}, ...] (start_iter 오름차순)
    """
    it = env.common_step_counter // max(1, steps_per_iteration)
    idx = 0
    for i, s in enumerate(stages):
        if it >= s["start_iter"]:
            idx = i
    s = stages[idx]
    ranges = env.command_manager.get_term(command_name).cfg.ranges
    ranges.lin_vel_x = tuple(s["lin_vel_x"])
    ranges.lin_vel_y = tuple(s["lin_vel_y"])
    ranges.ang_vel_z = tuple(s["ang_vel_z"])
    setattr(env, SLOPE_ATTR, float(s["max_slope_deg"]))
    return {"stage": float(idx), "max_slope_deg": float(s["max_slope_deg"]), "max_vx": float(s["lin_vel_x"][1])}
