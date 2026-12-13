"""RSL-RL 3.1.2의 ActorCritic과 PPO로 PostFire 정책을 파인튜닝한다.
vec_env에서 24스텝씩 모으고 training_log에 학습·종료·성능 통계를 쓴다.
체크포인트와 Isaac 및 MuJoCo가 공용으로 읽는 TorchScript actor를 저장한다.
"""

from collections import Counter
from copy import deepcopy
from importlib.metadata import version
import json
import math
from statistics import fmean
from time import perf_counter

import numpy as np
import psutil
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict
import torch
from torch import nn
import yaml

from contacts import EPISODE_STEPS, STEP_S
from evaluate import POLICY, REASONS, SCENE
from rewards import WEIGHTS
from training_log import TrainingLog, batch_metrics
from vec_env import HORIZON, STAGES, VectorEnv, stage_index

POLICY_CFG = dict(actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128],
                  activation="elu", init_noise_std=.3, noise_std_type="scalar",
                  actor_obs_normalization=False, critic_obs_normalization=False)
PPO_CFG = dict(value_loss_coef=.5, use_clipped_value_loss=True, clip_param=.2, entropy_coef=.001,
               num_learning_epochs=5, num_mini_batches=4, learning_rate=3e-4, schedule="adaptive",
               gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1., normalize_advantage_per_mini_batch=False)


def observations(array):
    return TensorDict({"policy": torch.from_numpy(array)}, batch_size=[len(array)])


@torch.no_grad()
def initialize(actor, path):
    jit = torch.jit.load(str(path), map_location="cpu").eval()
    state = jit.state_dict()
    pairs = [(value, state[key[:-6] + "bias"]) for key, value in state.items()
             if key.endswith("weight") and value.ndim == 2]
    layers = [m for m in actor.modules() if isinstance(m, nn.Linear)]
    for (w, b), layer in zip(pairs, layers, strict=True):
        if w.shape != layer.weight.shape or b.shape != layer.bias.shape:
            raise ValueError("TorchScript와 actor의 Linear 차원이 다릅니다.")
        layer.weight.copy_(w)
        layer.bias.copy_(b)
    return verify(actor, jit)


@torch.no_grad()
def verify(actor, jit):
    probe = torch.linspace(-1., 1., 48 * 8).reshape(8, 48)
    expected, actual = actor(probe), jit(probe)
    torch.testing.assert_close(actual, expected, rtol=0., atol=1e-4)
    return (actual - expected).abs().max().item()


def save(directory, alg, index, samples, args, options, warmup_end):
    path = directory / f"model_{index}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model_state_dict=alg.policy.state_dict(), optimizer_state_dict=alg.optimizer.state_dict(),
                    iter=index, infos={}, env_steps=samples, num_envs=args.num_envs, options=options,
                    warmup_end=warmup_end, base_lr=args.learning_rate, torch_rng=torch.get_rng_state()), tmp)
    tmp.replace(path)
    # RSL-RL의 MLP 컨테이너 의존성을 제거하고 Linear와 ELU만 내보낸다.
    # children()은 공유된 ELU를 한 번만 내놓으므로 순차 컨테이너를 직접 순회한다.
    actor = nn.Sequential(*(deepcopy(layer) for layer in alg.policy.actor)).eval()
    exported = directory / "policy.pt"
    tmp = exported.with_suffix(".tmp")
    torch.jit.script(actor).save(str(tmp))
    error = verify(alg.policy.actor, torch.jit.load(str(tmp), map_location="cpu").eval())
    tmp.replace(exported)
    return error


def aggregate(episodes):
    if not episodes:
        return {}
    reasons, lengths, terms, _ = zip(*episodes)
    counts = Counter(reasons)
    return dict(reward=fmean(sum(t.values()) for t in terms), length=fmean(lengths),
                rewards={k: fmean(t[k] for t in terms) / (EPISODE_STEPS * STEP_S) for k in WEIGHTS},
                terminations={k: counts[k] / len(episodes) for k in REASONS})


def rollout(alg, env, obs, stage):
    episodes = []
    xy = yaw = 0.
    with torch.inference_mode():
        for _ in range(HORIZON):
            actions = alg.act(obs)
            state, reward, done, timeout, ended, vx_error, wz_error = env.step(actions.numpy(), stage)
            if not np.isfinite(state).all() or not np.isfinite(reward).all():
                raise FloatingPointError("관측 또는 보상에 NaN·Inf 발생")
            obs = observations(state)
            alg.process_env_step(obs, torch.from_numpy(reward), torch.from_numpy(done),
                                 {"time_outs": torch.from_numpy(timeout)})
            episodes.extend(ended)
            xy += vx_error
            yaw += wz_error
        alg.compute_returns(obs)
    return obs, episodes, float(xy / HORIZON), float(yaw / HORIZON)


def update(alg):
    # RSL-RL의 역전파를 변경하지 않고 각 미니배치에서 클리핑 직전의 노름을 기록한다.
    norms = []

    def record(grads):
        norms.append(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads if g is not None])).item())

    trainable = tuple(p for p in alg.policy.parameters() if p.requires_grad)
    handle = torch.autograd.graph.register_multi_grad_hook(trainable, record)
    try:
        loss = alg.update()
    finally:
        handle.remove()
    # 3.1.2의 storage.clear()는 쓰기 위치만 0으로 되돌린다.
    s = alg.storage
    with torch.no_grad():
        if not torch.all(alg.policy.std > 0):
            raise FloatingPointError("PPO 탐색 표준편차가 양수가 아닙니다.")
        mean = alg.policy.actor(s.observations["policy"])
        logp = torch.distributions.Normal(mean, alg.policy.std).log_prob(s.actions).sum(-1)
        ppo = batch_metrics(s.actions_log_prob.numpy(), logp.numpy(), s.returns.numpy(),
                            s.values.numpy(), alg.clip_param)
    ppo.update(value_loss=loss["value_function"], policy_loss=loss["surrogate"], entropy=loss["entropy"],
               grad_norm=fmean(norms), learning_rate=alg.learning_rate, target_kl=alg.desired_kl,
               noise_std=alg.policy.std.detach().mean().item())
    if any(not math.isfinite(val) for val in ppo.values() if val is not None):
        raise FloatingPointError(f"PPO에 NaN·Inf 발생 {ppo}")
    return ppo


def memory_mib():
    main = psutil.Process()
    return sum(p.memory_info().rss for p in [main, *main.children(recursive=True)]) / 2**20


def train(args, configure):
    if version("rsl-rl-lib") != "3.1.2":
        raise RuntimeError("requirements-train.txt의 rsl-rl-lib==3.1.2를 설치하세요.")
    if not SCENE.is_file():
        raise FileNotFoundError("먼저 robot.py와 scene.py로 postfire_scene.xml을 생성하세요.")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.resume, weights_only=True, map_location="cpu") if args.resume else {}
    options, config = configure(args, checkpoint)
    torch.manual_seed(config["seed"])
    count = args.num_envs
    start = int(checkpoint["iter"]) + 1 if args.resume else 0
    samples = checkpoint.get("env_steps", start * count * HORIZON)
    warmup = min(args.critic_warmup, args.max_iterations - 1)
    if args.resume:
        warmup = max(0, checkpoint.get("warmup_end", 0) - start)
    stop = start + args.max_iterations
    first_stage = stage_index(start, samples, config["curriculum"])
    initial = observations(np.zeros((count, 48), np.float32))
    policy = ActorCritic(initial, {"policy": ["policy"], "critic": ["policy"]}, 12, **POLICY_CFG)
    override_lr = args.learning_rate is not None
    args.learning_rate = args.learning_rate or checkpoint.get("base_lr", PPO_CFG["learning_rate"])
    algorithm = dict(PPO_CFG, learning_rate=args.learning_rate)
    alg = PPO(policy, **algorithm)
    alg.init_storage("rl", count, HORIZON, initial, [12])
    initial_error = None
    if args.resume:
        policy.load_state_dict(checkpoint["model_state_dict"])
        alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if override_lr:
            for group in alg.optimizer.param_groups:
                group["lr"] = args.learning_rate
        alg.learning_rate = alg.optimizer.param_groups[0]["lr"]
        if "torch_rng" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng"])
    else:
        initial_error = initialize(policy.actor, POLICY)
    before = [p.detach().clone() for p in policy.actor.parameters()]
    initial_std = policy.std.detach().clone()
    print(f"[시작] iter={start} 환경={count} 작업자={args.workers} 예열={warmup} actor 오차={initial_error}", flush=True)
    with TrainingLog(args.run_name, root=args.log_root, iterations=args.max_iterations, start=start,
                     num_envs=count, warmup=min(warmup, args.max_iterations), seed=config["seed"],
                     resume=args.resume.resolve() if args.resume else None) as log:
        folder = log.directory
        params = folder / "params"
        params.mkdir()
        agent = dict(policy=POLICY_CFG, algorithm=algorithm, seed=config["seed"], num_steps_per_env=HORIZON,
                     num_envs=count, workers=args.workers, critic_warmup=warmup, start=start,
                     max_iterations=args.max_iterations, save_interval=args.save_interval,
                     initial_lr=alg.learning_rate, warmup_schedule="fixed", device="cpu",
                     versions={k: version(k) for k in ("torch", "mujoco", "numpy", "rsl-rl-lib", "tensordict")})
        (params / "agent.yaml").write_text(yaml.safe_dump(agent, sort_keys=False))
        print(f"[결과] {folder.resolve()}", flush=True)
        with VectorEnv(config, count, args.workers, start, first_stage) as env:
            (params / "env.yaml").write_text(yaml.safe_dump(
                dict(config, num_envs=count, scene=str(SCENE), startup=list(env.params)), sort_keys=False))
            obs = observations(env.initial)
            elapsed = peak = 0.
            with (folder / "iterations.jsonl").open("w") as stream:
                for i in range(start, stop):
                    began = perf_counter()
                    frozen = i < start + warmup
                    if i in (start, start + warmup):
                        policy.actor.requires_grad_(not frozen)
                        policy.std.requires_grad_(not frozen)
                        alg.schedule = "fixed" if frozen else PPO_CFG["schedule"]
                        if not frozen and warmup:
                            alg.learning_rate = args.learning_rate
                            for group in alg.optimizer.param_groups:
                                group["lr"] = alg.learning_rate
                    stage = stage_index(i, samples, config["curriculum"])
                    obs, episodes, xy, yaw = rollout(alg, env, obs, stage)
                    metrics = update(alg)
                    duration = perf_counter() - began
                    elapsed += duration
                    samples += count * HORIZON
                    rss = memory_mib()
                    peak = max(peak, rss)
                    delta = max((p.detach() - old).abs().max().item()
                                for p, old in zip(policy.actor.parameters(), before))
                    if frozen and (delta != 0 or not torch.equal(initial_std, policy.std)):
                        raise RuntimeError("예열 중 actor 또는 std가 변경됐습니다.")
                    if i == stop - 1 and not frozen and not delta > 0:
                        raise RuntimeError("학습 후 actor 변화량이 0입니다.")
                    fps = count * HORIZON / duration
                    summary = aggregate(episodes)
                    grace = [e[3] for e in episodes if e[3] is not None]
                    extra = {"Perf/rss_mib": rss, "Perf/env_steps": samples, "Policy/actor_delta": delta}
                    if config["contact_grace"] and grace:
                        extra["Diagnostics/recovery_rate"] = fmean(grace)
                    log.write(i, fps=fps, stage=stage, slope=STAGES[stage][1], error_xy=xy,
                              error_yaw=yaw, ppo=metrics, extra=extra, **summary)
                    record = dict(iter=i, env_steps=samples, stage=stage, schedule=alg.schedule,
                                  actor_delta=delta, episodes=len(episodes), sps=fps, rss_mib=rss,
                                  error_xy=xy, error_yaw=yaw, **metrics, **summary)
                    print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                    print(f"[{i+1}/{stop}] {alg.schedule} value={metrics['value_loss']:.8g} "
                          f"actor Δ={delta:.6g} {fps:.0f} sps {rss:.0f} MiB", flush=True)
                    if (i + 1) % args.save_interval == 0 or i == stop - 1 or i + 1 == start + warmup:
                        error = save(folder, alg, i, samples, args, options, start + warmup)
            log.actor_delta = delta
            result = dict(initial_error=initial_error, export_error=error, actor_delta=delta,
                          samples=count * HORIZON * args.max_iterations, elapsed_s=elapsed,
                          mean_sps=count * HORIZON * args.max_iterations / elapsed, peak_rss_mib=peak)
            (folder / "benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False))
            print(result)
