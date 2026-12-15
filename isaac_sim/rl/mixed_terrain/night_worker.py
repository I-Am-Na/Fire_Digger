"""야간 학습의 한 구간을 독립적인 Isaac Lab 프로세스로 실행한다.
학습은 매 초기화마다 구역·방향을 재추첨하고 50회마다 모델과 옵티마이저를 저장한다.
검증은 기존 6구간 첫 에피소드 평가기를 사용한다.
v2 훈련에서만 저속 추종과 선택 관절 감점을 적용하고 구역 이탈을 실패로 처리한다.
"""
import argparse
from pathlib import Path
import time

from evaluate import configure, measure, reset_mixed
from night import network, pools, validation
from trials import batches, read, table, write
from train_blind_rough_flat import TASK


def selected_joint_acc(env, asset_cfg):
    import torch

    acc = env.scene[asset_cfg.name].data.joint_acc
    return torch.linalg.vector_norm(acc[:, asset_cfg.joint_ids], dim=1)


def boundary_failure(env):
    terms = env.termination_manager
    return (terms.get_term("tile_exit") | terms.get_term("map_exit")).float()


def configure_trial(cfg):
    from isaaclab.managers import RewardTermCfg

    cfg.rewards.base_linear_velocity.params["std"] = 0.25
    cfg.rewards.base_angular_velocity.params["std"] = 0.5
    cfg.rewards.joint_acc.func = selected_joint_acc
    cfg.terminations.tile_exit.time_out = False
    cfg.terminations.map_exit.time_out = False
    # 보상 관리자가 제어 주기 0.02초를 곱하므로 이탈 한 번에 1점을 감점한다.
    cfg.rewards.boundary_failure = RewardTermCfg(func=boundary_failure, weight=-50.0)


def reset_train(env, env_ids):
    import torch

    for k, (poses, centers) in enumerate(env.night_bank):
        ids = env_ids[(env_ids < 10) if k == 0 else (env_ids >= 10)]
        if not len(ids):
            continue
        draw = torch.randint(len(poses), (len(ids),), device=env.device)
        env.mixed_pose[ids] = poses[draw]
        env.mixed_center[ids] = centers[draw]
    reset_mixed(env, env_ids)


def install_bank(env, groups):
    import torch

    def tensor(rows, key):
        return torch.tensor([r[key] for r in rows], dtype=torch.float32, device=env.device)
    env.night_bank = [(tensor(rows,"pose"),tensor(rows,"center")) for rows in groups]
    env.mixed_pose = torch.zeros((env.num_envs,7),device=env.device)
    env.mixed_center = torch.zeros((env.num_envs,2),device=env.device)


def train(raw, args, settings):
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner
    from spot_vision_flat import HIDDEN, check_vision

    base = raw.unwrapped
    install_bank(base, pools(args.world, settings["level"], settings["stage"]))
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent.seed = base.cfg.seed
    agent.save_interval = 100
    agent.max_iterations = 100
    agent.policy.actor_hidden_dims = HIDDEN.copy()
    agent.policy.critic_hidden_dims = [128]*3
    agent.policy.init_noise_std = .2
    agent.algorithm.learning_rate = 1e-4
    agent.algorithm.schedule = "fixed"
    agent.algorithm.entropy_coef = .001
    folder = args.folder
    first = folder/"model_49.pt"
    start = 50 if first.is_file() else 0
    source = first if start else args.model

    class Runner(OnPolicyRunner):
        def save(self, path, infos=None):
            i = self.current_learning_iteration
            if i not in (49,99):
                return
            target = folder/f"model_{i}.pt"
            if target.exists():
                return
            temp = target.with_suffix(".part")
            super().save(str(temp), infos)
            network(temp,"cpu")
            temp.replace(target)

        def log(self, locs, *values, **kwargs):
            super().log(locs, *values, **kwargs)
            step = self.current_learning_iteration+1
            if step % 50 == 0:
                self.save(None)
            if step % 5 == 0 or step == 1:
                def average(seq):
                    return round(float(sum(seq)/len(seq)),4) if len(seq) else None
                info = dict(n=args.n-100+step, time=time.time(), reward=average(locs["rewbuffer"]),
                            length=average(locs["lenbuffer"]), losses={k:float(v) for k,v in locs["loss_dict"].items()})
                info["terms"] = {k:float(v) for k,v in base.extras.get("log",{}).items()
                                 if k.startswith(("Episode_Reward/","Episode_Termination/"))}
                write(folder/"progress.json",info)

    env = RslRlVecEnvWrapper(raw,clip_actions=agent.clip_actions)
    check_vision(base)
    runner = Runner(env,agent.to_dict(),log_dir=str(folder),device=base.device)
    runner.load(str(source),map_location=base.device)
    runner.current_learning_iteration = start
    print(f"[시작] {source} · {settings}",flush=True)
    runner.learn(num_learning_iterations=100-start,init_at_random_ep_len=False)
    runner.writer.close()


def work(args, app):
    import gymnasium as gym
    import torch

    training = args.phase=="train"
    cfg = configure(args.world,args.device,64 if training else 100,True)
    cfg.log_dir = str(args.folder)
    if training:
        settings = read(args.folder/"settings.json")
        if settings.get("trial"):
            configure_trial(cfg)
        cfg.seed = 42+args.n
        cfg.events.reset_base.func = reset_train
        cfg.commands.base_velocity.resampling_time_range = (3.,3.)
        cfg.commands.base_velocity.rel_standing_envs = .2
        cfg.observations.policy.enable_corruption = True
        for key, weight in settings["weights"].items():
            getattr(cfg.rewards,key).weight = weight
        write(args.folder/"weights.json",{k:v.weight for k,v in vars(cfg.rewards).items() if hasattr(v,"weight")})
    raw = gym.make(TASK,cfg=cfg)
    try:
        base = raw.unwrapped
        if abs(base.step_dt-.02)>1e-6 or base.observation_manager.group_obs_dim["policy"] != (235,):
            raise ValueError("Vision 입력 또는 제어 주기 오류")
        if training:
            train(raw,args,settings)
        else:
            groups = [validation(args.world)] if args.phase=="validate" else batches(args.world,"full")
            net = network(args.model,base.device)
            rows = []
            with torch.inference_mode():
                for i, group in enumerate(groups):
                    print(f"[평가] {i+1}/{len(groups)}",flush=True)
                    rows.extend(measure(base,net,app,group,True))
            table(args.folder/f"{args.phase}.csv",rows)
            write(args.folder/f"{args.phase}.json",rows)
    finally:
        raw.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("train","validate","holdout"))
    parser.add_argument("folder",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("world",type=Path)
    parser.add_argument("n",type=int)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        work(args,app)
    finally:
        app.close()
