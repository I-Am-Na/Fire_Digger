"""Spot Vision V3의 NVIDIA 원본 20열과 평지·저상 돌 8열을 함께 구성한다.
전진과 후진을 분리해 평가하고 돌 중앙 통과와 진행 거리를 보상한다.
postfire10k_env의 네 발 스폰·지형 관리자·명령 주기를 공유한다.
관측과 평가 맵은 바꾸지 않고 추가 상태는 학습용 보상과 복구에만 쓴다.
"""
import math

import numpy as np
import torch

import postfire10k_env as base
from vision150_terrain import PROBES, ground, plane, relative_tilt

NAMES = base.NAMES + ("flat", "rock", "rock_slope")
WIDTHS = base.WIDTHS + (2, 3, 3)
NCOLS = sum(WIDTHS)
KINDS = np.repeat(np.arange(len(NAMES)), WIDTHS)
RADII = (.40, .32, .47, .36, .50, .30, .42, .52, .34, .44)
# 명령 한 칸 3초. 경사와 돌은 중앙을 향해 진입하고, 나머지는 타일 중앙에서 시작한다.
ROUTES = (
    ("hold", "go", "left", "right", "back", "hold"),
    ("go", "go", "slow", "hold", "back", "hold"),
    ("hold", "back", "back", "hold", "go", "hold"),
    ("spin", "go", "side", "reverse_spin", "back", "hold"),
    ("go", "go", "back", "back", "go", "hold"),
    ("hold", "go", "hold", "go", "drag", "hold"),
    ("go", "go", "go", "go", "hold", "hold"),
    ("hold", "go", "go", "go", "go", "hold"),
    ("go", "go", "go", "hold", "back", "hold"),
    ("back", "drag", "drag", "hold", "go", "hold"),
)
GENERAL = (0, 0, 1, 2, 3, 4, 5, 9)
SLOPE = (0, 4, 5, 5, 6, 7, 8, 8)
ROCK = (6, 6, 6, 6, 7, 7, 8, 8)


def _tile(difficulty, cfg, *, rock, incline):
    """돌 주변 2.5 cm 간격의 단일 충돌 표면. 가장자리에서는 기울기를 0 높이로 연결한다."""
    import trimesh

    if tuple(cfg.size) != (8., 8.):
        raise ValueError("V3 타일 크기 변경")
    level = min(9, int(difficulty * 10))
    radius = RADII[level]
    height = (.03 + .01*level) if rock else 0.
    grade = (.04 + .02*level) if incline else 0.
    edge = np.linspace(.6, 4., 18)
    axis = np.r_[-edge[:0:-1], np.linspace(-.6, .6, 49), edge[1:]] if rock else np.array([-4., 4.])
    x, y = np.meshgrid(axis, axis)
    taper = np.clip((4.-np.maximum(abs(x), abs(y)))/1.2, 0., 1.)
    # 동일 난이도에서도 돌 가장자리 경사가 다른 둥근 돌과 낮은 턱을 섞는다.
    power = 2 + 8 * ((difficulty * 10) % 1)
    z = grade*x*taper + height*np.clip(1-(np.hypot(x,y)/radius)**power, 0., 1.)
    points = np.column_stack((x.ravel()+4., y.ravel()+4., z.ravel()))
    n = len(axis)
    i = np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    faces = np.vstack((np.column_stack((i,i+1,i+n+1)), np.column_stack((i,i+n+1,i+n))))
    return [trimesh.Trimesh(points, faces, process=False)], np.array([4.,4.,height])


def flat_tile(difficulty, cfg):
    return _tile(difficulty, cfg, rock=False, incline=False)


def training_tile(difficulty, cfg):
    return _tile(difficulty, cfg, rock=True, incline=False)


def inclined_tile(difficulty, cfg):
    return _tile(difficulty, cfg, rock=True, incline=True)


def extend_generator(gen, terrain_cfg):
    base.verify_generator(gen)
    if tuple(gen.difficulty_range) != (0., 1.):
        raise ValueError("V3 난이도 범위 변경")
    # 원본 순서와 생성 파라미터 유지. Isaac Lab은 비율을 합으로 정규화한다.
    gen.num_cols = NCOLS
    for name, width, fn in zip(NAMES[6:], WIDTHS[6:], (flat_tile, training_tile, inclined_tile)):
        gen.sub_terrains[name] = terrain_cfg(function=fn, proportion=width/20)
    weights = np.array([t.proportion for t in gen.sub_terrains.values()])
    actual = np.searchsorted(np.cumsum(weights/weights.sum()), np.arange(NCOLS)/NCOLS + .001, side="right")
    if not np.array_equal(actual, KINDS):
        raise ValueError("V3 지형 열 구성 불일치")


def layout(n, device="cpu"):
    if n not in (32, 256):
        raise ValueError("V3 환경 수 오류")
    ids = torch.arange(n, device=device)
    cols = torch.div(ids, n/NCOLS, rounding_mode="floor").long()
    return cols, ids % 4 == 2


def start_pose(cols, draw):
    slopes = (cols >= 16) & (cols < 20)
    rocks = cols >= 22
    side = (draw[0]*4).floor() * (math.pi/2)
    heading = (draw[0]*8).floor() * (math.pi/4)
    heading = torch.where(slopes, side + (draw[1]-.5)*(math.pi/4), heading)
    axis = torch.stack((heading.cos(), heading.sin()), dim=1)
    offset = torch.where(slopes[:,None], -2.5*torch.stack((side.cos(), side.sin()), dim=1), 0.)
    offset = torch.where(rocks[:,None], -(1.45 + draw[1][:,None]*.85)*axis, offset)
    idx = (draw[2]*8).long()
    bank = cols.new_tensor((GENERAL, SLOPE, ROCK))
    route = bank[slopes.long() + 2*rocks.long(), idx]
    return offset, heading, route


def promote(history, levels, outcome):
    return base.promote(history, levels, outcome, wins=2, losses=2)


def verdict(total, motion, failed, levels, rock, crossed):
    """전·후진을 따로 판정한다. 한쪽의 초과 이동으로 반대쪽의 미달을 만회할 수 없다."""
    _, dist, _, turn, rotation, _, _, _, worst = total.unbind(1)
    requested = motion[:, ::2]
    measured = motion[:, 1::2]
    fraction = torch.where(requested > .1, measured/requested.clamp_min(.1), 1.).amin(dim=1)
    turn_ratio = torch.where(turn > .3, rotation/turn.clamp_min(.3), 1.)
    target = torch.where(levels < 4, .50, .65)
    good = ((dist >= 1.) & (fraction >= target) & (turn_ratio >= .5)
            & (worst <= .22) & (~rock | crossed))
    bad = failed | (rock & ~crossed) | (fraction < .25) | (turn_ratio < .25) | (worst > .35)
    return (good & ~bad).long() - bad.long()


class Progress(base.Progress):
    layout = staticmethod(layout)
    promote = staticmethod(promote)
    window = 3

    def __init__(self, n, device):
        super().__init__(n, device)
        self.flat = (self.columns >= 20) & (self.columns < 22)
        self.adaptive &= ~self.flat
        self.rock = self.columns >= 22
        self.slope = ((self.columns >= 16) & (self.columns < 20)) | (self.columns >= 25)
        self.motion = self.total.new_zeros(n, 4)
        self.axis = self.total.new_zeros(n, 2)
        self.heading = self.axis.clone()
        self.straight_axis = self.axis.clone()
        self.last_direction = self.total.new_zeros(n)
        self.radii = self.total.new_tensor(RADII)
        self.probes = self.total.new_tensor(PROBES)
        self.entered = self.rock.new_zeros(n)
        self.missed = self.rock.new_zeros(n)
        self.crossed = self.rock.new_zeros(n)
        self.stats = self.columns.new_zeros(n, 5)
        self.ceiling = 3

    def plan(self, ids, draw):
        offset, heading, routes = start_pose(self.columns[ids], draw)
        self.axis[ids] = torch.stack((heading.cos(), heading.sin()), dim=1)
        self.heading[ids] = self.axis[ids]
        self.last_direction[ids] = 0.
        self.routes[ids] = base.commands(routes, torch.where(draw[3] > .5, 1., -1.), ROUTES)
        self.motion[ids] = 0.
        self.entered[ids] = self.missed[ids] = self.crossed[ids] = False
        return offset, heading

    def snapshot(self):
        return dict(super().snapshot(), stats=self.stats.cpu().clone())

    def restore(self, state):
        super().restore(state)
        self.stats.copy_(state["stats"])

    def sample_levels(self, n):
        return torch.randint(self.ceiling+1, (n,), device=self.levels.device)

    def judge(self, ids, failed, levels, active):
        m = self.motion[ids]
        forward, reverse = m[:,0] > .1, m[:,2] > .1
        passed = ~failed
        observations = torch.stack((forward, forward & passed & (m[:,1] >= .7*m[:,0]),
                                    reverse, reverse & passed & (m[:,3] >= .5*m[:,2]),
                                    self.rock[ids] & self.crossed[ids] & passed), dim=1)
        self.stats[ids] += (active[:,None] & observations).long()
        return verdict(self.total[ids], m, failed, levels, self.rock[ids], self.crossed[ids])

    def end(self, ids, failed, completed):
        super().end(ids, failed, completed)
        self.levels[ids] = torch.where(self.flat[ids], 0, self.levels[ids])


def curriculum(env, env_ids, start):
    if hasattr(env, "pf"):
        iteration = start + env.common_step_counter//24
        env.pf.ceiling = min(9, 3 + 2*(iteration//500))
    else:
        terrain = env.scene.terrain
        flat = (terrain.terrain_types >= 20) & (terrain.terrain_types < 22)
        terrain.terrain_levels[flat] = 0
    return base.update_terrain(env, env_ids, Progress)


def crossing(p, xy, moving, failed):
    """돌 반경 안에서 중앙 통로를 지킨 뒤 반경보다 65 cm 더 나간 최초 한 번만 인정한다."""
    radius = p.radii[p.levels]
    along = (xy*p.axis).sum(1)
    lateral = (xy[:,1]*p.axis[:,0] - xy[:,0]*p.axis[:,1]).abs()
    zone = p.rock & (along.abs() <= radius)
    inside = lateral <= (.8*radius).clamp_max(.35)
    p.entered |= zone & inside
    p.missed |= zone & ~inside
    event = (p.rock & p.entered & ~p.missed & ~p.crossed & moving & ~failed
             & (along >= radius+.65))
    p.crossed |= event
    return event


def advance(p, command, position, yaw, dt):
    """매 스텝 실제 XY 변위를 측정한다. 직선 구간 시작 방위를 유지해 선회로 거리를 채우지 못하게 한다."""
    vx = command[:,0]
    sign = vx.sign()
    turning = command[:,2] != 0
    new_axis = turning | (p.last_direction != sign)
    p.straight_axis[:] = torch.where(new_axis[:,None], p.heading, p.straight_axis)
    axis = torch.where((p.rock & (vx > 0))[:,None], p.axis, p.straight_axis)
    distance = ((position - p.position)*axis).sum(1)*sign
    p.motion[:,0] += dt*vx.clamp_min(0.)
    p.motion[:,1] += distance*(vx > 0)
    p.motion[:,2] += dt*(-vx).clamp_min(0.)
    p.motion[:,3] += distance*(vx < 0)
    p.position.copy_(position)
    p.heading[:] = torch.stack((yaw.cos(),yaw.sin()), dim=1)
    p.last_direction[:] = torch.where(turning, 0., sign)
    return (distance/(dt*vx.abs().clamp_min(.15))).clamp(-1., 1.)


def direction_reward(env):
    data = env.scene["robot"].data
    cmd = env.command_manager.get_command("base_velocity")
    return advance(env.pf, cmd, data.root_pos_w[:, :2], data.heading_w, env.step_dt)


def rock_reward(env):
    xy = env.scene["robot"].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    moving = env.command_manager.get_command("base_velocity")[:, 0] > 0
    # Isaac Lab의 dt 곱을 상쇄해 횡단 1건당 고정량을 지급한다.
    return crossing(env.pf, xy, moving, env.termination_manager.terminated).float()/env.step_dt


def slope_penalty(up, normal, slope):
    flat = up[:, :2].square().sum(1)
    matched = relative_tilt(up, normal).square()
    return torch.where(slope, .2*flat + .8*matched, flat)


def orientation(env):
    from isaaclab.utils.math import quat_apply

    data = env.scene["robot"].data
    up = quat_apply(data.root_link_quat_w, -data.GRAVITY_VEC_W)
    xy = data.root_link_pos_w[:,None,:2] + env.pf.probes
    _, normal = plane(ground(env, xy))
    return slope_penalty(up, normal, env.pf.slope)


def configure(args):
    from isaaclab.managers import RewardTermCfg
    from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg

    cfg = base.configure(args)
    extend_generator(cfg.scene.terrain.terrain_generator, SubTerrainBaseCfg)
    cfg.curriculum.terrain_levels.func = curriculum
    cfg.curriculum.terrain_levels.params = {"start": args.start}
    cfg.observations.policy.height_map.noise.std = .025
    cfg.rewards["rew_lin_vel_xy"].params["std"] = .30
    cfg.rewards["pen_flat_orientation"].func = orientation
    cfg.rewards["rew_direction"] = RewardTermCfg(func=direction_reward, weight=.9)
    cfg.rewards["rew_crossing"] = RewardTermCfg(func=rock_reward, weight=.4)
    return cfg
