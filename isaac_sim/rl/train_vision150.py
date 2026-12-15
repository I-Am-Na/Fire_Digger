"""평지 150회 Spot Vision을 NVIDIA 10×20 지형에 적응시키는 학습 진입점이다.
기준 모델의 독립 사본과 새 실행 폴더를 만들고 기존 2116 평가기로만 비교한다.
100회마다 체크포인트를 보존하고 검증 결과와 실제 정책 변화량을 분리해 기록한다.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil

from rough_validation import validate
from spot_run_status import RunStatus
from train_blind_rough_flat import TASK
from train_vision_rough import ROBOT, inputs


def save_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def needs_check(step, total):
    return total > 2 and (step in (100, 300, total) or step % 500 == 0)


def train(args, status, launch_env, baseline):
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    from spot_vision_flat import check_vision
    import vision150_policy as policy
    from vision150_terrain import configure, terrain_stats

    folder = args.folder
    warmup = 1 if args.iterations == 2 else 50
    source = policy.read_source(folder / "baseline/model_149.pt")
    cfg = configure(args)
    cfg.log_dir = str(folder)
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent.seed = args.seed
    agent.num_steps_per_env = 24
    agent.policy.actor_hidden_dims = policy.ACTOR.copy()
    agent.policy.critic_hidden_dims = policy.CRITIC.copy()
    agent.policy.init_noise_std = .2
    agent.policy.actor_obs_normalization = agent.policy.critic_obs_normalization = False
    agent.algorithm.learning_rate = policy.ACTOR_LR
    agent.algorithm.schedule = "fixed"  # 회차 경계에서만 Transfer.finish가 정책 학습률을 조절한다.
    agent.algorithm.clip_param = .10
    agent.algorithm.num_learning_epochs = 3
    agent.algorithm.num_mini_batches = 4
    agent.algorithm.entropy_coef = .001
    agent.algorithm.desired_kl = policy.KL_TARGET
    agent.max_iterations = args.iterations
    agent.save_interval = 100
    dump_yaml(str(folder / "params/env.yaml"), cfg)
    dump_yaml(str(folder / "params/agent.yaml"), agent)
    save_json(folder / "params/transfer.json", dict(
        version=policy.VERSION, warmup=warmup, anchor=policy.ANCHOR, actor_lr_max=policy.ACTOR_LR,
        critic_lr=policy.CRITIC_LR, kl_target=policy.KL_TARGET, flat_envs=args.num_envs // 4,
        actor_lr_control="post_update_kl", source_optimizer=False, source_std=True,
        std_bounds=[.85, 1.10], validation=[n for n in range(1, args.iterations+1) if needs_check(n, args.iterations)]))
    failed = []
    best = dict(baseline) if baseline else None
    if best:
        save_json(folder / "recommended.json", best)

    class Runner(OnPolicyRunner):
        def save(self, path, infos=None):
            # RSL-RL의 자동 저장과 log의 완료 회차 기준 저장이 중복될 수 있다.
            step = self.current_learning_iteration + 1
            path = Path(path)
            if (step % 100 and step != args.iterations) or path.exists():
                return
            tmp = path.with_suffix(".partial")
            super().save(str(tmp), dict(version=policy.VERSION, warmup=warmup,
                                        levels=base.scene.terrain.terrain_levels.cpu(),
                                        moves=base.v150_moves.cpu(), seed=args.seed))
            tmp.replace(path)

        def log(self, locs, *values, **kwargs):
            nonlocal best
            step = self.current_learning_iteration + 1
            losses = {k: float(v) for k, v in locs["loss_dict"].items()}
            if not all(math.isfinite(v) for v in losses.values()):
                raise FloatingPointError(f"PPO 손실 오류 {losses}")
            super().log(locs, *values, **kwargs)
            report = self.transfer.finish(step)
            for key, value in report.items():
                self.writer.add_scalar("Transfer/" + key, float(value), step)
            levels = base.scene.terrain.terrain_levels[base.v150_flat:]
            record = dict(step=step, losses=losses, **report, level_counts=torch.bincount(
                levels, minlength=10).tolist(), cumulative_up_down=base.v150_moves.tolist())
            if step % 100 == 0 or step == args.iterations:
                record["training_terrain"] = terrain_stats(base)
            with (folder / "learning.jsonl").open("a") as f:
                print(json.dumps(record, allow_nan=False), file=f)
            status.update("training", iteration=step, **report)
            if step % 100 == 0 or step == args.iterations:
                path = folder / f"model_{step-1}.pt"
                self.save(path)
                if not path.is_file():
                    raise FileNotFoundError(path)
            if needs_check(step, args.iterations):
                status.update("evaluating")
                result = validate(folder, step, launch_env)
                if "error" in result:
                    failed.append(step)
                elif policy.candidate(result, baseline) and result["passed"] > best["passed"]:
                    best = result
                    save_json(folder / "recommended.json", best)
                status.update("training", last_validation=result, failed_checks=failed, recommended=best)

    raw = gym.make(TASK, cfg=cfg)
    try:
        base = raw.unwrapped
        robot = base.scene["robot"]
        names = [f"{leg}_{axis}" for axis in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]
        if (list(robot.joint_names) != names or abs(base.step_dt - .02) > 1e-6
                or cfg.actions.joint_pos.scale != .2 or not cfg.actions.joint_pos.use_default_offset):
            raise ValueError("150회 행동 인터페이스 불일치")
        if len(base.reward_manager.active_terms) != 15:
            raise ValueError(f"보상 15항 확인 필요 {base.reward_manager.active_terms}")
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        check_vision(base)
        runner = Runner(env, agent.to_dict(), log_dir=str(folder), device=base.device)
        tr = policy.Transfer(runner.alg, source, base.v150_flat, warmup, args.resume)
        if tr.resume_info is not None:
            info = tr.resume_info
            levels = base.scene.terrain.terrain_levels
            if info["seed"] != args.seed or info["levels"].shape != levels.shape:
                raise ValueError("이전 학습 환경 수와 시드를 확인하세요.")
            levels.copy_(info["levels"])
            base.v150_moves.copy_(info["moves"])
            # 물리 상태는 복원하지 않는다. 복원된 레벨에서 새 에피소드로 시작한다.
            env.reset()
            check_vision(base)
            previous = args.resume.parent / "validation_2116.jsonl"
            if previous.is_file():
                for line in previous.read_text().splitlines():
                    item = json.loads(line)
                    if (item["step"] <= tr.start and policy.candidate(item, baseline)
                            and item["passed"] > best["passed"] and Path(item["model"]).is_file()):
                        best = item
                save_json(folder / "recommended.json", best)
        runner.transfer = tr
        runner.current_learning_iteration = tr.start
        if tr.start >= args.iterations:
            raise ValueError("재개 시점이 목표 회차 이상입니다.")
        print(f"[150회 이식] actor, critic, std 로드 · 관측 정규화 없음 · 원본 Adam 초기화 · "
              f"재개 {tr.start} · 실제 Adam 학습률 {[g['lr'] for g in tr.opt.param_groups]} · "
              f"초기 정책 동결 {tr.frozen} · 평지 {base.v150_flat} / 전체 {args.num_envs}", flush=True)
        status.update("training", start=tr.start, actual_lrs=[g["lr"] for g in tr.opt.param_groups])
        runner.learn(num_learning_iterations=args.iterations-tr.start, init_at_random_ep_len=False)
        runner.writer.close()
        final = folder / f"model_{args.iterations - 1}.pt"
        state = torch.load(final, map_location="cpu", weights_only=True)
        if not state["optimizer_state_dict"]["state"] or not all(
                torch.isfinite(v).all() for v in state["model_state_dict"].values()):
            raise FloatingPointError("최종 저장 모델 확인 실패")
        if all(torch.equal(a, b) for a, b in zip(tr.teacher.parameters(), runner.alg.policy.actor.parameters())):
            raise RuntimeError("동결 해제 후 정책 갱신 없음")
        print(f"[150회 기반 학습 완료] {final}", flush=True)
    finally:
        raw.close()
    status.update("completed", final=args.iterations, failed_checks=failed, recommended=best)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--iterations", type=int, choices=(2, 300, 3000), default=3000)
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    env = os.environ.copy()
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.folder = args.folder.resolve(strict=True)
    if any(p.name != "train.log" for p in args.folder.iterdir()):
        parser.error("기존 폴더를 덮어쓸 수 없습니다.")
    if args.num_envs < 32 or args.num_envs % 4 or (args.resume and args.iterations != 3000):
        parser.error("환경 수는 32 이상 4의 배수, 재개는 3,000회 실행 전용입니다.")
    args.robot = ROBOT
    from vision150_policy import SOURCE, DIGEST, read_source
    hashes = inputs()
    hashes[str(SOURCE)] = DIGEST
    backup = args.folder / "baseline"
    backup.mkdir()
    shutil.copyfile(SOURCE, backup / SOURCE.name)
    read_source(backup / SOURCE.name)
    status = RunStatus()
    status.begin(args.folder, seed=args.seed, num_envs=args.num_envs, iterations=args.iterations,
                 initial_policy=str(SOURCE), hashes=hashes, robot=str(ROBOT), vision=True,
                 match_eval_contacts=True, resume=str(args.resume) if args.resume else None)
    app = None
    try:
        baseline = None
        if args.iterations > 2:
            status.update("evaluating", iteration=0)
            baseline = validate(backup, 150, env)
            if "error" in baseline:
                raise RuntimeError(f"기준 평가 실패 {baseline}")
            if baseline["flat"] != 15 or abs(baseline["passed"] - 72) > 3:
                raise RuntimeError(f"기준 72/100, 평지 15/15와 재현 차이 확인 필요 {baseline}")
        status.update("initializing")
        app = AppLauncher(args).app
        train(args, status, env, baseline)
    except BaseException as exc:
        status.update("failed", error=str(exc))
        raise
    finally:
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
