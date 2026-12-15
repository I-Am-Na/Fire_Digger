"""평지→경사→혼합→실제맵 커리큘럼 1단계(Phase) 실행기: train / eval / video / viewer 모드.
- train : 자체 PPO(rsl_rl 동일 구조, tensordict/torch 버전 충돌 회피)로 model_8k.pt(spot_vision) 또는 이전 단계 가중치를 이어 학습, 반복마다 live.json(웹 대시보드) 갱신
- eval  : 커리큘럼을 끈 고정 평가(모든 레벨 균등 배치, 결정적 정책)로 생존율·속도추종·레벨별 지표 JSON 저장
- video : 단계별 대표 구간(경사 레벨별 오르막/내리막 등)을 MP4 로 녹화
- viewer: GUI 창에서 학습 중인 최신 정책(latest_policy.pt)을 주기적으로 다시 불러와 실시간 표시
연동: fire_digger_rl.curriculum (태스크), scripts/curriculum_pipeline.py (단계 자동 진행·게이트·보고서)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import deque
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

BASE_CKPT = RL_DIR / ".assets" / "spot_vision" / "model_8k.pt"
OBS_DIM, ACT_DIM = 235, 12


def build_parser() -> argparse.ArgumentParser:
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description="Fire_Digger 커리큘럼 단계 실행기")
    p.add_argument("--mode", choices=["train", "eval", "video", "viewer"], required=True)
    p.add_argument("--phase", type=int, choices=[1, 2, 3, 4, 5], required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--session_dir", type=str, required=True)
    p.add_argument("--ckpt", type=str, default=None, help="train: 초기 가중치 / eval·video: 평가할 가중치")
    p.add_argument("--num_envs", type=int, default=None)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--min_iterations", type=int, default=200, help="조기 종료 판단 전 최소 반복")
    p.add_argument("--critic_warmup", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy_coef", type=float, default=0.004)
    p.add_argument("--max_init_std", type=float, default=0.5)
    p.add_argument("--gate", type=str, default="{}", help="조기 종료용 게이트 JSON (pipeline 이 전달)")
    p.add_argument("--out", type=str, default=None, help="eval JSON / video MP4 출력 경로")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    AppLauncher.add_app_launcher_args(p)
    return p


# ───────────────────────── 공통 유틸 ─────────────────────────
def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def make_env(phase: int, num_envs: int, seed: int, eval_mode: bool, render_mode: str | None = None):
    import gymnasium as gym

    import fire_digger_rl  # noqa: F401  (태스크 등록)
    from fire_digger_rl.curriculum import PHASE_META
    from fire_digger_rl.curriculum import env_cfg as ec

    task, cls_name, _ = PHASE_META[phase]
    cfg = getattr(ec, cls_name)()
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    if eval_mode:
        cfg = ec.make_eval_cfg(cfg)
    env = gym.make(task, cfg=cfg, render_mode=render_mode)
    return env, cfg


def build_actor(device):
    import torch.nn as nn

    actor = nn.Sequential(
        nn.Linear(OBS_DIM, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, ACT_DIM)
    ).to(device)
    actor.eval()
    return actor


def load_actor(actor, path: Path, device) -> int:
    import torch

    data = torch.load(str(path), map_location=device, weights_only=False)
    sd = data.get("model_state_dict", data)
    actor.load_state_dict({k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")}, strict=True)
    return int(data.get("iter", 0)) if isinstance(data, dict) else 0


def payload_stats(raw_env) -> dict:
    """몸통(접힌 팔·갈퀴 포함) 기본 질량과 환경별 추가 하중 통계."""
    robot = raw_env.scene["robot"]
    masses = robot.root_physx_view.get_masses()[:, 0].float()
    default = robot.data.default_mass[:, 0].float().to(masses.device)
    total = robot.root_physx_view.get_masses().float().sum(dim=1)
    add = masses - default
    return {
        "body_default_kg": round(float(default[0]), 3),
        "robot_total_mean_kg": round(float(total.mean()), 3),
        "payload_min_kg": round(float(add.min()), 3),
        "payload_max_kg": round(float(add.max()), 3),
        "payload_mean_kg": round(float(add.mean()), 3),
        "_per_env": add.cpu(),
    }


def terrain_info(raw_env) -> dict | None:
    """generator 지형이면 (rows, cols, 열→서브지형 이름 매핑)."""
    terrain = raw_env.scene.terrain
    gen = terrain.cfg.terrain_generator
    if terrain.cfg.terrain_type != "generator" or gen is None:
        return None
    import numpy as np

    names = list(gen.sub_terrains.keys())
    props = np.array([gen.sub_terrains[k].proportion for k in names], dtype=float)
    cum = np.cumsum(props / props.sum())
    col_type = []
    for c in range(gen.num_cols):
        idx = int(np.min(np.where(c / gen.num_cols + 0.001 < cum)[0]))
        col_type.append(names[idx])
    return {"rows": gen.num_rows, "cols": gen.num_cols, "col_type": col_type, "curriculum": bool(gen.curriculum)}


# ───────────────────────── train ─────────────────────────
class ActorCritic:
    """model_8k.pt(RSL-RL) 와 state_dict 키가 같은 Actor-Critic (actor.*, critic.*, std)."""

    @staticmethod
    def build(device):
        import torch
        import torch.nn as nn

        class _AC(nn.Module):
            def __init__(self):
                super().__init__()
                mlp = lambda out: nn.Sequential(  # noqa: E731
                    nn.Linear(OBS_DIM, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, out)
                )
                self.actor = mlp(ACT_DIM)
                self.critic = mlp(1)
                self.std = nn.Parameter(torch.ones(ACT_DIM))

            def dist(self, obs):
                return torch.distributions.Normal(self.actor(obs), self.std.clamp(0.05, 1.5).expand(obs.shape[0], ACT_DIM))

            def value(self, obs):
                return self.critic(obs).squeeze(-1)

        return _AC().to(device)


class EarlyStop(Exception):
    pass


def run_train(args, simulation_app) -> None:
    import torch
    import torch.nn as nn

    from fire_digger_rl.curriculum import PHASE_META
    from fire_digger_rl.curriculum.terrains import level_to_slope_deg
    from torch.utils.tensorboard import SummaryWriter

    session = Path(args.session_dir)
    session.mkdir(parents=True, exist_ok=True)
    attempt_dir = session / f"phase{args.phase}_a{args.attempt}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    num_envs = args.num_envs or (64 if args.smoke else 4096)
    iters = 3 if args.smoke else args.iterations
    warmup = 0 if args.smoke else min(args.critic_warmup, iters // 4)
    gate = json.loads(args.gate or "{}")
    task, _, phase_name = PHASE_META[args.phase]

    env, _ = make_env(args.phase, num_envs, args.seed, eval_mode=False)
    raw_env = env.unwrapped
    dev = raw_env.device
    pay = payload_stats(raw_env)
    pay.pop("_per_env")
    tinfo = terrain_info(raw_env)
    print(f"[curriculum] Phase {args.phase} {phase_name} | envs={num_envs} | 하중 {pay}", flush=True)

    # ── PPO 하이퍼파라미터 (spot_vision agent.yaml 기반, 파인튜닝용 lr/entropy 하향) ──
    T, gamma, lam = 24, 0.99, 0.95
    clip, vcoef, ent_coef, desired_kl, epochs, n_mb = 0.2, 1.0, args.entropy_coef, 0.01, 5, 4
    lr = args.lr

    ac = ActorCritic.build(dev)
    init = Path(args.ckpt) if args.ckpt else BASE_CKPT
    data = torch.load(str(init), map_location=dev, weights_only=False)
    ac.load_state_dict(data["model_state_dict"], strict=True)
    with torch.no_grad():
        ac.std.clamp_(0.05, args.max_init_std)
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    print(f"[curriculum] 초기 가중치 {init} (iter {data.get('iter')}) | std={ac.std.mean().item():.3f}", flush=True)

    writer = SummaryWriter(log_dir=str(attempt_dir), flush_secs=10)
    live_path = session / "live.json"
    latest_policy = session / "latest_policy.pt"
    best_path = attempt_dir / "best.pt"

    def save(path: Path, it: int, extra: dict | None = None):
        tmp = path.with_suffix(".tmp")
        torch.save({"model_state_dict": ac.state_dict(), "optimizer_state_dict": opt.state_dict(), "iter": it,
                    "phase": args.phase, "infos": extra or {}}, str(tmp))
        tmp.replace(path)

    obs_b = torch.zeros(T, num_envs, OBS_DIM, device=dev)
    act_b = torch.zeros(T, num_envs, ACT_DIM, device=dev)
    logp_b = torch.zeros(T, num_envs, device=dev)
    mu_b = torch.zeros(T, num_envs, ACT_DIM, device=dev)
    val_b = torch.zeros(T, num_envs, device=dev)
    rew_b = torch.zeros(T, num_envs, device=dev)
    done_b = torch.zeros(T, num_envs, device=dev)

    obs = env.reset()[0]["policy"]
    raw_env.episode_length_buf = torch.randint_like(raw_env.episode_length_buf, high=int(raw_env.max_episode_length))
    ep_ret = torch.zeros(num_envs, device=dev)
    ep_len = torch.zeros(num_envs, device=dev)
    ret_hist, len_hist = deque(maxlen=200), deque(maxlen=200)

    hist_keys = ("it", "reward", "ep_len", "survival", "vel_err", "yaw_err", "level", "slope_deg", "fps", "std", "lr", "score")
    H = {k: [] for k in hist_keys}
    E: dict[str, float] = {}
    best_score, best_it, streak = -1.0, None, 0
    level_win = deque(maxlen=120)
    t0, last_write = time.time(), 0.0
    stop_reason = None

    def ema(k, v, a=0.1):
        E[k] = v if k not in E else (1 - a) * E[k] + a * v
        return E[k]

    try:
        for it in range(1, iters + 1):
            ti = time.time()
            in_warmup = it <= warmup
            ep_infos: dict[str, list[float]] = {}
            # ── 롤아웃 ──
            with torch.no_grad():
                for s in range(T):
                    d = ac.dist(obs)
                    a = d.sample()
                    obs_b[s], act_b[s], mu_b[s] = obs, a, d.mean
                    logp_b[s] = d.log_prob(a).sum(-1)
                    val_b[s] = ac.value(obs)
                    nobs_d, r, term, trunc, extras = env.step(a)
                    nobs = nobs_d["policy"]
                    r = r.clone()
                    # [버그 수정] 시간 초과/맵 끝(truncation)은 실패가 아니므로 V(s')로 부트스트랩
                    if trunc.any():
                        r = r + gamma * ac.value(nobs) * trunc.float()
                    rew_b[s] = r
                    done_b[s] = (term | trunc).float()
                    ep_ret += r
                    ep_len += 1
                    dn = (term | trunc).nonzero(as_tuple=False).squeeze(-1)
                    if dn.numel():
                        ret_hist.extend(ep_ret[dn].tolist())
                        len_hist.extend(ep_len[dn].tolist())
                        ep_ret[dn] = 0
                        ep_len[dn] = 0
                        for k, v in extras.get("log", {}).items():
                            try:
                                ep_infos.setdefault(k, []).append(float(v.float().mean()) if isinstance(v, torch.Tensor) else float(v))
                            except Exception:
                                pass
                    obs = nobs
                last_v = ac.value(obs)
                adv = torch.zeros_like(rew_b)
                gae = torch.zeros(num_envs, device=dev)
                for s in reversed(range(T)):
                    nv = last_v if s == T - 1 else val_b[s + 1]
                    nt = 1.0 - done_b[s]
                    delta = rew_b[s] + gamma * nv * nt - val_b[s]
                    gae = delta + gamma * lam * nt * gae
                    adv[s] = gae
                ret = adv + val_b
            t_col = time.time() - ti

            # ── PPO 업데이트 ──
            b_obs, b_act = obs_b.reshape(-1, OBS_DIM), act_b.reshape(-1, ACT_DIM)
            b_logp, b_val, b_ret = logp_b.reshape(-1), val_b.reshape(-1), ret.reshape(-1)
            b_adv = adv.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            N = b_obs.shape[0]
            mb = N // n_mb
            stats = {"surrogate": 0.0, "value": 0.0, "entropy": 0.0, "kl": 0.0}
            nupd = 0
            for _ in range(epochs):
                perm = torch.randperm(N, device=dev)
                for i in range(n_mb):
                    idx = perm[i * mb:(i + 1) * mb]
                    d = ac.dist(b_obs[idx])
                    logp = d.log_prob(b_act[idx]).sum(-1)
                    ent = d.entropy().sum(-1).mean()
                    v = ac.value(b_obs[idx])
                    v_clip = b_val[idx] + (v - b_val[idx]).clamp(-clip, clip)
                    v_loss = torch.max((v - b_ret[idx]).square(), (v_clip - b_ret[idx]).square()).mean()
                    if in_warmup:
                        # Critic 예열: 보상·하중이 바뀌었으므로 actor 고정, 가치함수만 맞춤 (사전학습 걸음새 보호)
                        loss, s_loss, kl = vcoef * v_loss, torch.zeros(()), 0.0
                    else:
                        lr_ratio = logp - b_logp[idx]
                        ratio = lr_ratio.exp()
                        with torch.no_grad():
                            kl = float(((ratio - 1) - lr_ratio).mean())
                        if kl > 2 * desired_kl:
                            lr = max(1e-5, lr / 1.5)
                        elif 0 < kl < desired_kl / 2:
                            lr = min(1e-3, lr * 1.5)
                        for g in opt.param_groups:
                            g["lr"] = lr
                        a_ = b_adv[idx]
                        s_loss = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - clip, 1 + clip)).mean()
                        loss = s_loss + vcoef * v_loss - ent_coef * ent
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if in_warmup:
                        for p in list(ac.actor.parameters()) + [ac.std]:
                            p.grad = None
                    nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                    opt.step()
                    stats["surrogate"] += float(s_loss)
                    stats["value"] += float(v_loss)
                    stats["entropy"] += float(ent)
                    stats["kl"] += kl
                    nupd += 1
            stats = {k: v / nupd for k, v in stats.items()}
            dt = time.time() - ti

            # ── 지표 ──
            means = {k: sum(v) / len(v) for k, v in ep_infos.items() if v}
            term_frac = {k.split("/", 1)[1]: v for k, v in means.items() if k.startswith("Episode_Termination/")}
            ok_t = term_frac.get("time_out", 0.0) + term_frac.get("out_of_bounds", 0.0)
            bad_t = sum(v for k, v in term_frac.items() if k not in ("time_out", "out_of_bounds"))
            surv = ok_t / (ok_t + bad_t) if (ok_t + bad_t) > 0 else E.get("surv", 0.0)
            vel_err = means.get("Metrics/base_velocity/error_vel_xy", E.get("vel", 1.0))
            yaw_err = means.get("Metrics/base_velocity/error_vel_yaw", float("nan"))
            level, level_hist = 0.0, []
            if tinfo and tinfo["curriculum"]:
                tl = raw_env.scene.terrain.terrain_levels
                level = float(tl.float().mean())
                level_hist = torch.bincount(tl.long(), minlength=tinfo["rows"]).tolist()
            rew = sum(ret_hist) / len(ret_hist) if ret_hist else 0.0
            eplen = sum(len_hist) / len(len_hist) if len_hist else 0.0
            fps = T * num_envs / max(dt, 1e-6)
            std = float(ac.std.clamp(0.05, 1.5).mean())
            e_s, e_v, e_l = ema("surv", surv), ema("vel", vel_err), ema("lvl", level)
            level_frac = (e_l / max(1, tinfo["rows"] - 1)) if (tinfo and tinfo["curriculum"]) else 1.0
            score = e_s * math.exp(-e_v / 0.25) * (0.4 + 0.6 * level_frac)
            row = (it, rew, eplen, surv, vel_err, yaw_err, level,
                   level_to_slope_deg(level) if args.phase == 2 else None, fps, std, lr, score)
            for k, v in zip(hist_keys, row):
                H[k].append(None if (isinstance(v, float) and not math.isfinite(v)) else (round(v, 5) if isinstance(v, float) else v))

            step = it - 1
            for k, v in (("Train/mean_reward", rew), ("Train/mean_episode_length", eplen), ("Eval/survival", surv),
                         ("Metrics/base_velocity/error_vel_xy", vel_err), ("Curriculum/terrain_levels", level),
                         ("Perf/total_fps", fps), ("Policy/mean_noise_std", std), ("Loss/learning_rate", lr),
                         ("Score/selection", score), *[(f"Loss/{k}", v) for k, v in stats.items()],
                         *[(k, v) for k, v in means.items() if k.startswith(("Episode_Reward/", "Episode_Termination/"))]):
                if isinstance(v, float) and math.isfinite(v):
                    writer.add_scalar(k, v, step)

            if not in_warmup and it >= warmup + 10 and score > best_score:
                best_score, best_it = score, it
                save(best_path, it, {"score": score})
            if it % 20 == 0 or it == 1:
                tmp = latest_policy.with_suffix(".tmp")
                torch.save({"model_state_dict": ac.state_dict(), "iter": it, "phase": args.phase}, str(tmp))
                tmp.replace(latest_policy)
            if it % 100 == 0:
                save(attempt_dir / f"model_{it}.pt", it)

            # 조기 종료: 게이트를 여유 있게 넘고, (커리큘럼 단계는) 높은 레벨에서 정체되면 종료
            level_win.append(e_l)
            good = e_s >= gate.get("survival", 1.1) + 0.01 and e_v <= gate.get("vel_err", -1.0)
            if tinfo and tinfo["curriculum"]:
                plateau = len(level_win) == level_win.maxlen and (level_win[-1] - level_win[0]) < 0.15
                good = good and plateau and e_l >= gate.get("train_level", 0.0)
            streak = streak + 1 if (good and not in_warmup) else 0
            stop = it >= args.min_iterations and streak >= 40

            if it == 1 or it % 25 == 0 or it == iters:
                print(f"[P{args.phase} a{args.attempt} | {it}/{iters}] rew={rew:+.2f} surv={surv:.3f} vel_err={vel_err:.3f} "
                      f"level={level:.2f} std={std:.3f} lr={lr:.1e} fps={fps:,.0f} ({t_col:.2f}s+{dt - t_col:.2f}s)", flush=True)
            now = time.time()
            if now - last_write > 1.0 or stop or it == iters:
                last_write = now
                el = now - t0
                atomic_json(live_path, {
                    "status": "warmup" if in_warmup else "training",
                    "phase": args.phase, "phase_name": phase_name, "attempt": args.attempt, "task": task,
                    "iter": it, "max_iter": iters, "elapsed_s": round(el, 1), "eta_s": round(el / it * (iters - it), 1),
                    "num_envs": num_envs, "payload": pay, "terrain": tinfo, "best_it": best_it, "best_score": round(best_score, 4),
                    "good_streak": streak, "gate": gate,
                    "latest": {"reward": rew, "ep_len": eplen, "survival": surv, "vel_err": vel_err, "yaw_err": yaw_err,
                               "level": level, "fps": fps, "std": std, "lr": lr, "score": score},
                    "ema": {"survival": e_s, "vel_err": e_v, "level": e_l},
                    "level_hist": level_hist,
                    "reward_terms": {k.split("/", 1)[1]: round(v, 5) for k, v in means.items() if k.startswith("Episode_Reward/")},
                    "terminations": {k: round(v, 4) for k, v in term_frac.items()},
                    "history": H, "updated_at": now,
                })
            if stop:
                stop_reason = f"early_stop@{it} (게이트 충족 + 레벨 정체 40회 연속)"
                raise EarlyStop()
        stop_reason = f"completed@{iters}"
    except EarlyStop:
        pass
    finally:
        writer.flush()
        writer.close()

    save(attempt_dir / "last.pt", len(H["it"]))
    if not best_path.is_file():
        shutil.copy(attempt_dir / "last.pt", best_path)
    summary = {
        "phase": args.phase, "attempt": args.attempt, "stop_reason": stop_reason, "iterations_done": len(H["it"]),
        "best_it": best_it, "best_score": best_score, "last": str(attempt_dir / "last.pt"), "best": str(best_path),
        "payload": pay, "init_ckpt": str(init), "train_time_s": round(time.time() - t0, 1), "final_ema": E,
    }
    atomic_json(attempt_dir / "train_summary.json", summary)
    live = json.loads(live_path.read_text()) if live_path.is_file() else {}
    live.update(status="train_done", stop_reason=stop_reason)
    atomic_json(live_path, live)
    print(f"[curriculum] 학습 종료: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    env.close()


# ───────────────────────── eval ─────────────────────────
def run_eval(args, simulation_app) -> None:
    import torch

    from fire_digger_rl.curriculum.rewards import terrain_normal_w
    from fire_digger_rl.curriculum.terrains import level_to_slope_deg

    num_envs = args.num_envs or (64 if args.smoke else 1024)
    env, _ = make_env(args.phase, num_envs, args.seed + 1000, eval_mode=True)
    raw_env = env.unwrapped
    dev = raw_env.device
    actor = build_actor(dev)
    load_actor(actor, Path(args.ckpt), dev)
    pay = payload_stats(raw_env)
    pay_env = pay.pop("_per_env").to(dev)
    tinfo = terrain_info(raw_env)
    tm = raw_env.termination_manager

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    steps = int(raw_env.max_episode_length) + 2
    active = torch.ones(num_envs, dtype=torch.bool, device=dev)
    outcome = torch.zeros(num_envs, dtype=torch.long, device=dev)  # 0 생존, 1 body, 2 thigh, 3 tilt
    vel_sum = torch.zeros(num_envs, device=dev)
    yaw_sum = torch.zeros(num_envs, device=dev)
    spd_sum = torch.zeros(num_envs, device=dev)
    slope_max = torch.zeros(num_envs, device=dev)
    cnt = torch.zeros(num_envs, device=dev)
    terrain = raw_env.scene.terrain
    levels = terrain.terrain_levels.clone() if tinfo else None
    types = terrain.terrain_types.clone() if tinfo else None
    start_xy = raw_env.scene["robot"].data.root_pos_w[:, :2].clone()
    dist = torch.zeros(num_envs, device=dev)

    with torch.no_grad():
        for _ in range(steps):
            robot = raw_env.scene["robot"]
            cmd = raw_env.command_manager.get_command("base_velocity")
            v = robot.data.root_lin_vel_b
            w = robot.data.root_ang_vel_b
            vel_sum += torch.where(active, torch.linalg.vector_norm(cmd[:, :2] - v[:, :2], dim=-1), 0.0)
            yaw_sum += torch.where(active, (cmd[:, 2] - w[:, 2]).abs(), 0.0)
            spd_sum += torch.where(active, torch.linalg.vector_norm(v[:, :2], dim=-1), 0.0)
            n = terrain_normal_w(raw_env)
            slope = torch.rad2deg(torch.acos(n[:, 2].clamp(-1, 1)))
            slope_max = torch.where(active, torch.maximum(slope_max, slope), slope_max)
            dist = torch.where(active, torch.linalg.vector_norm(robot.data.root_pos_w[:, :2] - start_xy, dim=-1), dist)
            cnt += active.float()
            obs_dict, _, terminated, truncated, _ = env.step(actor(obs))
            obs = obs_dict["policy"]
            done = (terminated | truncated) & active
            if done.any():
                fail = terminated & active
                code = torch.where(tm.get_term("body_contact"), 1, torch.where(tm.get_term("thigh_contact"), 2, torch.where(tm.get_term("rollover"), 3, 1)))
                outcome = torch.where(fail, code, outcome)
                active = active & ~done
            if not active.any():
                break

    survived = outcome == 0
    cnt = cnt.clamp_min(1)
    vel_err = vel_sum / cnt
    yaw_err = yaw_sum / cnt

    def agg(mask):
        m = mask.sum().item()
        if m == 0:
            return None
        return {
            "n": int(m),
            "survival": round(float(survived[mask].float().mean()), 4),
            "vel_err": round(float(vel_err[mask].mean()), 4),
            "yaw_err": round(float(yaw_err[mask].mean()), 4),
            "mean_speed": round(float((spd_sum / cnt)[mask].mean()), 4),
            "max_slope_deg": round(float(slope_max[mask].mean()), 2),
            "distance_m": round(float(dist[mask].mean()), 2),
        }

    all_mask = torch.ones(num_envs, dtype=torch.bool, device=dev)
    result = {
        "phase": args.phase, "ckpt": args.ckpt, "num_envs": num_envs, "episode_s": raw_env.max_episode_length_s,
        "overall": agg(all_mask),
        "terminations": {"body": int((outcome == 1).sum()), "thigh": int((outcome == 2).sum()), "tilt": int((outcome == 3).sum())},
        "payload": pay,
        "payload_split": {
            "light_2_3kg": agg(pay_env < 3.0),
            "heavy_3_4kg": agg(pay_env >= 3.0),
        },
    }
    if tinfo:
        result["terrain"] = {k: v for k, v in tinfo.items() if k != "col_type"}
        if tinfo["curriculum"]:
            result["by_level"] = []
            for lv in range(tinfo["rows"]):
                r = agg(levels == lv)
                if r:
                    r["level"] = lv
                    if args.phase == 2:
                        r["nominal_slope_deg"] = round(level_to_slope_deg(lv), 1)
                    result["by_level"].append(r)
            top = levels >= tinfo["rows"] - 2
            result["top_levels"] = agg(top)
        col_type = torch.tensor([hash(t) for t in tinfo["col_type"]], device=dev)
        result["by_type"] = {}
        for name in sorted(set(tinfo["col_type"])):
            r = agg(col_type[types] == hash(name))
            if r:
                result["by_type"][name] = r
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, result)
    print(f"[curriculum eval] {json.dumps(result['overall'], ensure_ascii=False)} → {out}", flush=True)
    env.close()


# ───────────────────────── video ─────────────────────────
def _segments(phase: int, tinfo) -> list[dict]:
    fwd = [(0.0, (0.7, 0.0, 0.0))]
    if phase == 1:
        return [{"label": "flat ground", "level": 0, "type": None, "secs": 16,
                 "cmds": [(0, (0.8, 0, 0)), (5, (0.3, 0, 0.7)), (8, (0, 0.3, 0)), (11, (-0.4, 0, 0)), (14, (0.6, 0, -0.5))]}]
    if phase == 2:
        segs = []
        for lv in (1, 4, 7, 9):
            segs.append({"label": "uphill", "level": lv, "type": "pyramid_down", "secs": 7, "cmds": fwd})
            segs.append({"label": "downhill", "level": lv, "type": "pyramid_up", "secs": 6, "cmds": fwd})
        return segs
    if phase == 3:
        return [
            {"label": "rolling hills", "level": 8, "type": "hills", "secs": 9, "cmds": [(0, (0.7, 0, 0.2))]},
            {"label": "rough slope uphill", "level": 8, "type": "slope_rough_down", "secs": 8, "cmds": fwd},
            {"label": "rough slope downhill", "level": 9, "type": "slope_rough_up", "secs": 7, "cmds": fwd},
            {"label": "small bumps", "level": 5, "type": "rough", "secs": 8, "cmds": [(0, (0.8, 0, 0)), (4, (0.4, 0.2, 0.5))]},
        ]
    name = "smoothed mountain (terrain)" if phase == 4 else "smoothed mountain + rocks/logs/stumps"
    return [{"label": f"{name} #{i + 1}", "level": None, "type": None, "secs": 10,
             "cmds": [(0, (0.7, 0, 0)), (6, (0.5, 0, 0.4))]} for i in range(3)]


def run_video(args, simulation_app) -> None:
    import imageio.v2 as imageio
    import numpy as np
    import torch

    from fire_digger_rl.curriculum.rewards import terrain_normal_w

    env, cfg = make_env(args.phase, 1, args.seed + 7, eval_mode=True, render_mode="rgb_array")
    raw_env = env.unwrapped
    dev = raw_env.device
    actor = build_actor(dev)
    load_actor(actor, Path(args.ckpt), dev)
    pay = payload_stats(raw_env)
    payload_kg = float(pay.pop("_per_env")[0])
    tinfo = terrain_info(raw_env)
    cmd_term = raw_env.command_manager.get_term("base_velocity")
    cmd_term.cfg.resampling_time_range = (1e6, 1e6)
    try:
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.load_default(size=22) if hasattr(ImageFont, "load_default") else None
    except Exception:
        Image = None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    terrain = raw_env.scene.terrain
    frames = 0
    with imageio.get_writer(str(tmp), fps=25, codec="libx264", pixelformat="yuv420p", macro_block_size=16) as writer:
        for seg in _segments(args.phase, tinfo):
            if tinfo and seg["level"] is not None:
                cols = [i for i, t in enumerate(tinfo["col_type"]) if seg["type"] is None or t == seg["type"]]
                lvl = min(seg["level"], tinfo["rows"] - 1)
                terrain.terrain_levels[0] = lvl
                terrain.terrain_types[0] = cols[np.random.randint(len(cols))]
                terrain.env_origins[0] = terrain.terrain_origins[lvl, terrain.terrain_types[0]]
            obs = env.reset()[0]["policy"]
            steps = int(seg["secs"] / raw_env.step_dt)
            cmds = sorted(seg["cmds"])
            for s in range(steps):
                t = s * raw_env.step_dt
                cur = [c for c in cmds if c[0] <= t][-1][1]
                cmd_term.vel_command_b[0] = torch.tensor(cur, device=dev)
                with torch.no_grad():
                    obs_dict, _, term, trunc, _ = env.step(actor(obs))
                obs = obs_dict["policy"]
                robot = raw_env.scene["robot"]
                pos = robot.data.root_pos_w[0].tolist()
                yaw = float(torch.atan2(2 * (robot.data.root_quat_w[0, 0] * robot.data.root_quat_w[0, 3] + robot.data.root_quat_w[0, 1] * robot.data.root_quat_w[0, 2]),
                                        1 - 2 * (robot.data.root_quat_w[0, 2] ** 2 + robot.data.root_quat_w[0, 3] ** 2)))
                # 로봇 진행 방향 기준 측후방 추적 카메라
                ex = pos[0] - 2.4 * math.cos(yaw) + 1.4 * math.sin(yaw)
                ey = pos[1] - 2.4 * math.sin(yaw) - 1.4 * math.cos(yaw)
                raw_env.sim.set_camera_view((ex, ey, pos[2] + 1.1), (pos[0], pos[1], pos[2] - 0.1))
                if s % 2 == 0:
                    frame = env.render()
                    if frame is None:
                        continue
                    if Image is not None:
                        img = Image.fromarray(frame)
                        d = ImageDraw.Draw(img)
                        n = terrain_normal_w(raw_env)[0]
                        slope = math.degrees(math.acos(max(-1.0, min(1.0, float(n[2])))))
                        v = robot.data.root_lin_vel_b[0]
                        txt = (f"Phase {args.phase} | {seg['label']}" + (f" | level {seg['level']}" if seg["level"] is not None else "")
                               + f" | ground slope {slope:4.1f} deg\npayload +{payload_kg:.2f} kg | cmd vx {cur[0]:+.2f} vy {cur[1]:+.2f} wz {cur[2]:+.2f}"
                               + f" | actual vx {float(v[0]):+.2f} vy {float(v[1]):+.2f}")
                        d.rectangle((0, 0, img.width, 62), fill=(0, 0, 0))
                        d.text((12, 6), txt, fill=(255, 255, 255), font=font)
                        frame = np.asarray(img)
                    writer.append_data(frame)
                    frames += 1
                if bool(term[0]):
                    break  # 넘어진 장면까지 보여주고 다음 구간
    tmp.replace(out)
    print(f"[curriculum video] {frames} frames → {out}", flush=True)
    env.close()


# ───────────────────────── viewer ─────────────────────────
def run_viewer(args, simulation_app) -> None:
    import torch

    session = Path(args.session_dir)
    live_path = session / "live.json"
    latest = session / "latest_policy.pt"
    num_envs = args.num_envs or 12
    env, _ = make_env(args.phase, num_envs, args.seed + 3, eval_mode=True)
    raw_env = env.unwrapped
    dev = raw_env.device
    tinfo = terrain_info(raw_env)
    if tinfo and tinfo["curriculum"]:
        terrain = raw_env.scene.terrain
        for i in range(num_envs):
            lvl = round(i * (tinfo["rows"] - 1) / max(1, num_envs - 1))
            terrain.terrain_levels[i] = lvl
            terrain.terrain_types[i] = (i * 7) % tinfo["cols"]
            terrain.env_origins[i] = terrain.terrain_origins[lvl, terrain.terrain_types[i]]
    actor = build_actor(dev)
    mtime, loaded_it = 0.0, None
    obs = env.reset()[0]["policy"]
    follow, last_switch, last_check = num_envs - 1, 0.0, 0.0
    print(f"[viewer] Phase {args.phase} 실시간 뷰어 시작 (최신 정책 {latest})", flush=True)
    while simulation_app.is_running():
        now = time.time()
        if now - last_check > 10.0:
            last_check = now
            if latest.is_file() and latest.stat().st_mtime > mtime:
                try:
                    mtime = latest.stat().st_mtime
                    loaded_it = load_actor(actor, latest, dev)
                    print(f"[viewer] 정책 갱신: iter {loaded_it}", flush=True)
                except Exception as exc:  # 저장 중 읽기 등
                    print(f"[viewer] 정책 로드 재시도: {exc}", flush=True)
            try:
                live = json.loads(live_path.read_text())
                if int(live.get("phase", args.phase)) != args.phase or live.get("status") == "train_done":
                    print("[viewer] 단계 종료 → 뷰어 종료", flush=True)
                    break
            except Exception:
                pass
        if now - last_switch > 15.0:
            last_switch = now
            follow = (follow + 1) % num_envs
            raw_env.viewport_camera_controller.set_view_env_index(follow)
            lvl = int(raw_env.scene.terrain.terrain_levels[follow]) if tinfo and tinfo["curriculum"] else None
            print(f"[viewer] 카메라 → env {follow}" + (f" (level {lvl})" if lvl is not None else ""), flush=True)
        t0 = time.time()
        with torch.no_grad():
            obs = env.step(actor(obs) if loaded_it is not None else torch.zeros(num_envs, ACT_DIM, device=dev))[0]["policy"]
        sleep = raw_env.step_dt - (time.time() - t0)
        if sleep > 0:
            time.sleep(sleep)
    env.close()


def main() -> None:
    from isaaclab.app import AppLauncher

    args = build_parser().parse_args()
    if args.mode == "video":
        args.headless = True
        args.enable_cameras = True
    elif args.mode in ("train", "eval"):
        args.headless = True
    app = AppLauncher(args)
    simulation_app = app.app
    try:
        {"train": run_train, "eval": run_eval, "video": run_video, "viewer": run_viewer}[args.mode](args, simulation_app)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    finally:
        sys.stdout.flush()
    simulation_app.close()


if __name__ == "__main__":
    main()
