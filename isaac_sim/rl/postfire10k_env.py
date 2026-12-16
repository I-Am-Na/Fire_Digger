"""NVIDIA ROUGH_TERRAINS_CFG 6종에서 장착 Spot의 야간 보행 조건을 설정한다.
vision_rough의 보상 13항, 하중과 235개 관측을 유지하고 명령별 진행을 측정한다.
공통 스폰과 승급 이력 저장을 제공하며 V3는 배치·명령·승급 조건을 별도로 지정한다.
"""
import math

import numpy as np
import torch

from vision150_terrain import FEET, PROPORTIONS, TYPES, ground

NAMES = TYPES
WIDTHS = tuple(round(p*20) for p in PROPORTIONS)
KINDS = np.repeat(np.arange(len(NAMES)), WIDTHS)
SLOPE_START = sum(WIDTHS[:4])
# 6구간 × 3초. 경사 정지 후 재출발, 감속, 저속 후진, 제자리 회전과 옆걸음.
ROUTES = (
    ("hold", "go", "left", "right", "back", "hold"),
    ("hold", "go", "hold", "go", "drag", "hold"),
    ("hold", "go", "slow", "hold", "back", "hold"),
    ("hold", "spin", "go", "side", "reverse_spin", "hold"),
    ("hold", "go", "go", "back", "drag", "hold"),
)


def verify_generator(gen):
    """장기 학습과 동일한 NVIDIA 원본의 종류·열 순서·크기를 검사한다."""
    if ((gen.num_rows, gen.num_cols, tuple(gen.size)) != (10, 20, (8., 8.))
            or not gen.curriculum or tuple(gen.sub_terrains) != NAMES
            or tuple(t.proportion for t in gen.sub_terrains.values()) != PROPORTIONS):
        raise ValueError("NVIDIA 10×20 원본 지형 설정 불일치")


def layout(n, device="cpu"):
    if n not in (32, 256):
        raise ValueError("환경 수는 본학습 256, 점검 32")
    # TerrainImporter의 기본 열 배정을 그대로 사용한다. 각 지형에서 약 1/4은 난이도를 탐색한다.
    # 정수 나눗셈으로 대체하면 경계의 세 환경에서 Isaac Lab 배정과 달라질 수 있다.
    ids = torch.arange(n, device=device)
    cols = torch.div(ids, n/20, rounding_mode="floor").long()
    return cols, ids % 4 == 2


def start_pose(columns, draw):
    """경사 열의 중앙 평탄부를 벗어나 이탈 여유가 있는 안쪽으로 걷는다."""
    slope = columns >= SLOPE_START
    side = (draw[0]*4).floor() * (math.pi/2)
    axis = torch.stack((side.cos(), side.sin()), dim=1)
    offset = torch.where(slope[:,None], axis * 2.35, 0.)
    # 일반·역경사 모두 절반 정면, 나머지 좌·우 사선. 평탄부 타일은 8방향.
    diagonal = (draw[1] < .25).float() - (draw[1] >= .75).float()
    heading = torch.where(slope, side + math.pi + diagonal*(math.pi/4),
                          (draw[0]*8).floor() * (math.pi/4))
    routes = (draw[2]*len(ROUTES)).long()
    # 경사 열은 전진 전 제자리 회전하는 유형을 오르막 정지·재출발로 교체한다.
    routes = torch.where(slope & (routes == 3), 1, routes)
    return offset, heading, routes


def commands(routes, sign, sequences=ROUTES):
    values = dict(hold=(0, 0, 0), go=(.4, 0, 0), slow=(.15, 0, 0), back=(-.3, 0, 0),
                  drag=(-.15, 0, 0), left=(.35, 0, .4), right=(.35, 0, -.4),
                  spin=(0, 0, .4), reverse_spin=(0, 0, -.4), side=(0, .15, 0))
    bank = sign.new_tensor([[values[k] for k in row] for row in sequences])
    plan = bank[routes]
    plan[:, :, 1:] *= sign[:, None, None]
    return plan


def verdict(total, failed, levels):
    """전진·후진·횡이동은 명령 방향 투영, 회전은 부호, 정지는 구간 끝 1초로 판정한다."""
    seconds, dist, progress, turn, rotation, xy, yaw, _, worst = total.unbind(1)
    linear = progress / dist.clamp_min(.01)
    angular = rotation / turn.clamp_min(.01)
    high = levels >= 4
    required = torch.where(high, .70, .55)
    good = ((dist >= 1.15) & (linear >= required) & ((turn < .3) | (angular >= required))
            & (xy <= seconds * torch.where(high, .15, .20)) & (yaw <= seconds * .12)
            & (worst <= torch.where(high, .10, .15)))
    bad = failed | ((dist >= 1.15) & (linear < .4)) | ((turn >= .3) & (angular < .4)) | (worst > .2)
    return (good & ~bad).long() - bad.long()


def promote(history, levels, outcome, wins=4, losses=3):
    updated = torch.cat((history[:, 1:], outcome[:, None]), dim=1)
    full = (updated != 2).all(dim=1)
    delta = ((updated == 1).sum(1) >= wins).long() - ((updated == -1).sum(1) >= losses).long()
    delta *= full
    return (levels + delta).clamp(0, 9), updated.masked_fill(delta[:, None] != 0, 2)


class Progress:
    layout = staticmethod(layout)
    window = 5
    promote = staticmethod(promote)

    def plan(self, ids, draw):
        offset, heading, routes = start_pose(self.columns[ids], draw)
        self.routes[ids] = commands(routes, torch.where(draw[3] > .5, 1., -1.))
        return offset, heading

    def __init__(self, n, device):
        self.columns, self.field = self.layout(n, device)
        self.adaptive = ~self.field
        self.levels = torch.zeros_like(self.columns)
        self.history = self.columns.new_full((n, self.window), 2)
        self.moves = self.columns.new_zeros(2)
        self.total = torch.zeros(n, 9, device=device)
        self.routes = torch.zeros(n, 6, 3, device=device)
        self.frames = torch.zeros(n, dtype=torch.long, device=device)
        self.position = self.total.new_zeros(n, 2)
        self.feet = self.total.new_tensor(FEET)
        x, y, _ = self.feet.unbind(1)
        self.fit = torch.linalg.pinv(torch.stack((y, -x, torch.ones_like(x)), dim=1)).T
        self.counts = self.columns.new_zeros((n, 3))

    def snapshot(self):
        return {key: getattr(self, key).cpu().clone() for key in
                ("columns", "levels", "history", "moves", "counts")}

    def restore(self, state):
        if not torch.equal(state["columns"].cpu(), self.columns.cpu()):
            raise ValueError("지형 열 배치 변경")
        for key in ("levels", "history", "moves", "counts"):
            getattr(self, key).copy_(state[key])
        self.total.zero_()
        self.frames.zero_()

    def sample_levels(self, n):
        return torch.randint(10, (n,), device=self.levels.device)

    def judge(self, ids, failed, levels, active):
        return verdict(self.total[ids], failed, levels)

    def end(self, ids, failed, completed):
        active = (self.frames[ids] > 0) & (failed | completed)
        levels = self.levels[ids]
        outcome = self.judge(ids, failed, levels, active)
        self.counts[ids] += torch.stack((active, active & ~failed, active & (outcome > 0)), dim=1).long()
        use = active & self.adaptive[ids]
        new, hist = self.promote(self.history[ids], levels, outcome)
        self.moves += torch.stack(((use & (new > levels)).sum(), (use & (new < levels)).sum()))
        self.levels[ids] = torch.where(use, new, levels)
        self.history[ids] = torch.where(use[:, None], hist, self.history[ids])
        # 탐색군은 승급 이력과 별도로 현재 허용된 난이도에서 추첨한다.
        draw = self.sample_levels(len(ids))
        self.levels[ids] = torch.where(self.field[ids] & active, draw, self.levels[ids])
        self.total[ids] = 0.
        self.frames[ids] = 0


def curriculum(env, env_ids):
    return update_terrain(env, env_ids, Progress)


def update_terrain(env, env_ids, progress_type):
    terrain = env.scene.terrain
    first = not hasattr(env, "pf")
    if first:
        env.pf = progress_type(env.num_envs, env.device)
        if not torch.equal(terrain.terrain_types, env.pf.columns):
            raise ValueError("NVIDIA 지형 열 배정 확인 필요")
        env.pf.levels.copy_(terrain.terrain_levels)
    p = env.pf
    ids = env_ids
    if not first:
        done = env.termination_manager
        p.end(ids, done.terminated[ids] | done.get_term("terrain_out_of_bounds")[ids],
              done.get_term("time_out")[ids])
    terrain.terrain_levels[ids] = p.levels[ids]
    terrain.env_origins[ids] = terrain.terrain_origins[p.levels[ids], p.columns[ids]]
    return p.levels.float().mean()


def spawn(env, env_ids):
    from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

    p, ids = env.pf, env_ids
    n = len(ids)
    center = env.scene.env_origins[ids, :2]
    draw = torch.rand(4, n, device=env.device)
    offset, heading = p.plan(ids, draw)
    xy = center + offset + .12 * (torch.rand_like(center)-.5)
    p.position[ids] = xy
    roll, pitch = torch.zeros_like(heading), torch.zeros_like(heading)
    for i in range(4):
        q = quat_from_euler_xyz(roll, pitch, heading)
        local = quat_apply(q[:, None].expand(-1, 4, -1).reshape(-1, 4),
                           p.feet.expand(n, -1, -1).reshape(-1, 3)).view(n, 4, 3)
        target = ground(env, xy[:, None, :] + local[..., :2]) - local[..., 2]
        if i < 3:
            change = target @ p.fit
            roll = (roll + .8*change[:, 0]).clamp(-.48, .48)
            pitch = (pitch + .8*change[:, 1]).clamp(-.48, .48)
    if not torch.isfinite(target).all():
        raise RuntimeError("스폰 지면 감지 실패")
    z = target.amax(dim=1, keepdim=True) + .043
    robot = env.scene["robot"]
    robot.write_root_pose_to_sim(torch.cat((xy, z, q), dim=1), env_ids=ids)
    robot.write_root_velocity_to_sim(xy.new_zeros(n, 6), env_ids=ids)


def record_tracking(env, std, command_name):
    """기존 이동 보상식은 그대로 두고 리셋 전 상태만 집계한다."""
    p = env.pf
    cmd = env.command_manager.get_command(command_name)
    data = env.scene["robot"].data
    vel = data.root_lin_vel_b[:, :2]
    yaw = data.root_ang_vel_b[:, 2]
    speed = cmd[:, :2].norm(dim=1)
    turn = cmd[:, 2]
    along = (vel * cmd[:, :2]).sum(1) / speed.clamp_min(.01)
    err = (vel - cmd[:, :2]).square().sum(1)
    dt = env.step_dt
    p.total[:, :7] += dt * torch.stack((torch.ones_like(speed), speed, torch.minimum(along, speed),
                                       turn.abs(), torch.minimum(turn.sign()*yaw, turn.abs()),
                                       err.sqrt(), (yaw-turn).abs()), dim=1)
    phase = p.frames % 150
    hold = (speed == 0) & (turn == 0) & (phase >= 100)
    p.total[:, 7] += hold * vel.norm(dim=1) * dt
    p.total[:, 8] = torch.maximum(p.total[:, 8], p.total[:, 7])
    p.total[:, 7] *= phase != 149
    p.frames += 1
    return torch.exp(-err / std**2)


def outside(env):
    delta = env.scene["robot"].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return (delta.abs() >= 4.).any(dim=1)


def configure(args):
    import isaaclab.envs.mdp as mdp
    from vision_rough import configure as rough_config

    class SequenceCommand(mdp.UniformVelocityCommand):
        def _resample_command(self, env_ids):
            self.vel_command_b[env_ids] = self._env.pf.routes[env_ids, 0]

        def _update_command(self):
            p = self._env.pf
            index = (p.frames // 150).clamp_max(5)
            self.vel_command_b[:] = p.routes[torch.arange(self.num_envs, device=self.device), index]

    cfg = rough_config(args)
    verify_generator(cfg.scene.terrain.terrain_generator)
    cfg.episode_length_s = 18.
    cfg.curriculum.terrain_levels.func = curriculum
    cfg.curriculum.terrain_levels.params = {}
    cfg.events.reset_base.func = spawn
    cfg.events.reset_base.params = {}
    cfg.events.reset_robot_joints.params.update(position_range=(0., 0.), velocity_range=(0., 0.))
    cfg.commands.base_velocity.class_type = SequenceCommand
    cfg.commands.base_velocity.resampling_time_range = (30., 30.)
    cfg.commands.base_velocity.rel_standing_envs = 0.
    cfg.commands.base_velocity.ranges.lin_vel_x = (-.3, .4)
    cfg.commands.base_velocity.ranges.lin_vel_y = (-.15, .15)
    cfg.commands.base_velocity.ranges.ang_vel_z = (-.4, .4)
    cfg.terminations.terrain_out_of_bounds.func = outside
    cfg.terminations.terrain_out_of_bounds.params = {}
    cfg.terminations.terrain_out_of_bounds.time_out = False
    cfg.rewards["rew_lin_vel_xy"].func = record_tracking
    return cfg
