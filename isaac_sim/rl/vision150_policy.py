"""평지 150회 체크포인트를 같은 구조의 RSL-RL 정책으로 이어받는다.
초기에는 가치망만 갱신하고, 이후 평지 관측에서 동결된 기준 정책과의 차이를 줄인다.
행동 표준편차 범위를 제한하고 매 회차 정책 변화량과 실제 학습률을 기록한다.
"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path

import torch

SOURCE = (Path.home() / "fire_digger_rl_logs/rsl_rl/spot_postfire"
          / "2026-12-14_17-39-36_spot_vision_flat_xpf90sh9/model_149.pt")
DIGEST = "15fed3832b860ecef6f796af37030e5b1d668b4e3c1158eb61f2712bff53c5c8"
ACTOR = [512, 256, 128]
CRITIC = [128, 128, 128]
ACTOR_LR = 2.e-5
CRITIC_LR = 1.e-4
KL_TARGET = .008
ANCHOR = .10
VERSION = "vision150_10x20_v1"


def read_source(path=SOURCE):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"평지 150회 모델 해시 불일치 {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["iter"] != 149 or not all(torch.isfinite(t).all() for t in data["model_state_dict"].values()):
        raise ValueError("평지 150회 모델 확인 실패")
    return data


def load_policy(policy, state):
    if policy.actor_obs_normalization or policy.critic_obs_normalization:
        raise ValueError("150회 모델은 관측 정규화를 사용하지 않습니다.")
    # model_149.pt의 첫 층은 이미 SpotFlat 순서다. 공개 TorchScript의 재배열을 반복하지 않는다.
    policy.load_state_dict(state, strict=True)
    if policy.std.shape != (12,) or not (policy.std > 0).all():
        raise ValueError("행동 표준편차 오류")


def gaussian_kl(mu, sigma, new_mu, new_sigma):
    return ((new_sigma / sigma).log() +
            (sigma.square() + (new_mu - mu).square()) / (2 * new_sigma.square()) - .5).sum(-1).mean()


class Transfer:
    def __init__(self, algorithm, source, flat_count, warmup, resume=None):
        self.alg = algorithm
        policy = algorithm.policy
        load_policy(policy, source["model_state_dict"])
        self.teacher = deepcopy(policy.actor).eval().requires_grad_(False)
        self.std = policy.std.detach().clone()
        self.flat_count = flat_count
        self.warmup = warmup
        self.start = 0
        self.resume_info = None
        # 원본 옵티마이저의 평지 모멘텀과 학습률은 가져오지 않는다.
        self.opt = torch.optim.Adam([
            {"params": policy.actor.parameters(), "lr": ACTOR_LR},
            {"params": policy.critic.parameters(), "lr": CRITIC_LR},
            {"params": [policy.std], "lr": ACTOR_LR / 2},
        ])
        if resume is not None:
            data = torch.load(resume, map_location="cpu", weights_only=True)
            info = data["infos"]
            if not isinstance(info, dict) or info.get("version") != VERSION or info.get("warmup") != warmup:
                raise ValueError("동일 구성으로 저장한 장기 학습 모델만 재개할 수 있습니다.")
            load_policy(policy, data["model_state_dict"])
            self.opt.load_state_dict(data["optimizer_state_dict"])
            self.start = data["iter"] + 1
            self.resume_info = info
        algorithm.optimizer = self.opt
        algorithm.learning_rate = self.opt.param_groups[0]["lr"]
        self.set_phase(self.start)
        self.opt.register_step_pre_hook(self._imitate)
        self.opt.register_step_post_hook(self._bound_std)

    def set_phase(self, completed):
        self.frozen = completed < self.warmup
        self.alg.policy.actor.requires_grad_(not self.frozen)
        self.alg.policy.std.requires_grad_(not self.frozen)

    def _imitate(self, optimizer, args, kwargs):
        """PPO 미니배치마다 같은 롤아웃의 평지 표본에 대해서만 모방 경사를 더한다."""
        if self.frozen:
            return
        with torch.enable_grad():
            obs = self.alg.storage.observations["policy"][:, :self.flat_count].reshape(-1, 235)
            x = obs[torch.randint(len(obs), (128,), device=obs.device)]
            diff = (self.alg.policy.actor(x) - self.teacher(x)) / self.std
            (ANCHOR * diff.square().mean()).backward()
            torch.nn.utils.clip_grad_norm_(self.alg.policy.parameters(), 1., error_if_nonfinite=True)

    @torch.no_grad()
    def _bound_std(self, optimizer, args, kwargs):
        self.alg.policy.std.clamp_(min=.85 * self.std, max=1.10 * self.std)

    @torch.no_grad()
    def finish(self, completed):
        """RSL-RL 3.1.2는 update 후 버퍼 위치만 초기화한다. 다음 수집 전에 직전 분포와 대조한다."""
        storage = self.alg.storage
        obs = storage.observations["policy"]
        policy = self.alg.policy
        mu = policy.actor(obs.reshape(-1, 235)).view_as(storage.mu)
        kl = gaussian_kl(storage.mu, storage.sigma, mu, policy.std).item()
        x = obs[:, :self.flat_count].reshape(-1, 235)
        drift = (mu[:, :self.flat_count].reshape(-1, 12) - self.teacher(x)).square().mean().sqrt().item()
        if self.frozen and completed == self.warmup:
            if not all(torch.equal(a, b) for a, b in zip(policy.actor.parameters(), self.teacher.parameters())):
                raise RuntimeError("가치망 예열 중 정책 가중치가 변했습니다.")
        if not math.isfinite(kl + drift):
            raise FloatingPointError(f"정책 변화량 이상 KL={kl} flat_rmse={drift}")
        lr = self.opt.param_groups[0]["lr"]
        result = dict(critic_only=self.frozen, kl=kl, flat_action_rmse=drift,
                      actor_lr=0. if self.frozen else lr, critic_lr=self.opt.param_groups[1]["lr"],
                      std_min=policy.std.min().item(), std_max=policy.std.max().item())
        if not self.frozen:
            if kl > KL_TARGET:
                lr = max(2.e-6, lr * .6)
            elif kl < KL_TARGET / 3:
                lr = min(ACTOR_LR, lr * 1.05)
            self.opt.param_groups[0]["lr"] = self.alg.learning_rate = lr
            self.opt.param_groups[2]["lr"] = lr / 2
        self.set_phase(completed)
        return result


def candidate(record, baseline):
    """평지와 추종 오차가 보존된 2116 후보만 추천한다. 최종 합격 판정은 하지 않는다."""
    return ("error" not in record and record["flat"] == 15 and
            record["passed"] >= max(75, baseline["passed"] + 3) and
            record["xy"] <= baseline["xy"] + .02 and record["yaw"] <= baseline["yaw"] + .025)
