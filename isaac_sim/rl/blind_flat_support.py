"""팔과 갈퀴를 장착한 Spot의 몸체 높이와 기울기를 평가한다.
Isaac Lab의 루트 링크와 몸체 좌표계 중력으로 자세를 계산한다.
정상 범위에는 작은 가점을 주고 몸체가 낮아지거나 기울면 감점한다.
"""

from math import cos, radians

SUPPORT_PARAMS = dict(min_height=0.42, drop_range=0.10, tilt_start=10.0, tilt_limit=30.0)


def posture(env, world_dir=None):
    data = env.scene["robot"].data
    ground = env.scene.env_origins[:, 2]
    if world_dir is not None:
        from fire_digger_rl.mdp import ground_height
        ground = ground_height(env, data.root_link_pos_w[:, None, :2], world_dir)[:, 0]
    height = data.root_link_pos_w[:, 2] - ground
    upright = (-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
    return height, upright


def load_support(env, min_height, drop_range, tilt_start, tilt_limit, world_dir=None):
    """높이와 기울기의 중복 감점을 제한한다."""
    height, upright = posture(env, world_dir)
    drop = ((min_height - height) / drop_range).clamp(0.0, 1.0)
    start = cos(radians(tilt_start))
    tilt = ((start - upright) / (start - cos(radians(tilt_limit)))).clamp(0.0, 1.0)
    return 0.5 - 3.5 * (drop.square() + tilt).clamp(max=1.0)
