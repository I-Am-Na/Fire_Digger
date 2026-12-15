"""CENet 스타일 고유수용성 히스토리 추정기 + 로컬 지형 잠재 인코더 결합 Asymmetric PPO 모델.

하위 50 Hz 정책 (HistoryTerrainActorCritic):
  - Actor 결합 입력 (96D):
      o_t (45D) + v_hat (3D) + z_prop (16D) + z_terrain (32D)
      * o_t: ang_vel_b(3), proj_grav_b(3), cmd(3), dof_pos_rel(12), dof_vel(12), last_act(12)
      * hist_obs: 최근 H=10 스텝 (0.20 s) -> 450D -> MLP -> v_hat(3) + z_prop(16)
      * local_scan: 1.6m x 1.2m @ 0.1m (17x13 = 221D) -> MLP[128, 64] -> z_terrain(32, ELU)
      * Phase 1에서는 mask_terrain_scan=True로 z_terrain을 반드시 0.0 텐서로 마스킹
  - Asymmetric Critic 입력:
      Actor 특징(96D) + 특권 관측(240D: true_lin_vel(3), foot_forces(12), friction(1), ext_force(3), clean_scan(221))
  - 보조 손실: L_est = MSE(v_hat, v_true) (+ 선택적 다음 스텝 고유수용성 복원 손실)

상위 10 Hz 목표 주행 정책 (HighLevelNavActorCritic):
  - 상태 입력(15D): goal_rel(3: dist, cos_dir, sin_dir), v_hat(3), ang_vel(3), proj_grav(3), last_cmd(3)
  - 지형 입력(1x21x21 = 441D): 거시 경사 제거 2.5D 국소 단차 그리드 (4.0m x 4.0m @ 0.2m) -> 소형 2D CNN
  - 행동 출력(3D): [vx, vy, wz]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

# ── 차원 상수 (하위 50 Hz) ──
PROP_DIM = 45
HISTORY_STEPS = 10
HISTORY_DIM = PROP_DIM * HISTORY_STEPS  # 450
SCAN_GRID_H = 17  # 1.6 m / 0.1 m + 1
SCAN_GRID_W = 13  # 1.2 m / 0.1 m + 1
SCAN_DIM = SCAN_GRID_H * SCAN_GRID_W    # 221
LOW_ACTOR_OBS_DIM = PROP_DIM + HISTORY_DIM + SCAN_DIM  # 716

EST_VEL_DIM = 3
EST_LATENT_DIM = 16
TERRAIN_LATENT_DIM = 32
ACTOR_FUSED_DIM = PROP_DIM + EST_VEL_DIM + EST_LATENT_DIM + TERRAIN_LATENT_DIM  # 96

PRIV_LIN_VEL_DIM = 3
PRIV_FOOT_FORCE_DIM = 12
PRIV_FRICTION_DIM = 1
PRIV_EXT_FORCE_DIM = 3
PRIV_CLEAN_SCAN_DIM = SCAN_DIM  # 221
LOW_PRIV_OBS_DIM = (
    PRIV_LIN_VEL_DIM + PRIV_FOOT_FORCE_DIM + PRIV_FRICTION_DIM + PRIV_EXT_FORCE_DIM + PRIV_CLEAN_SCAN_DIM
)  # 240
LOW_ACTION_DIM = 12

# ── 차원 상수 (상위 10 Hz) ──
HIGH_STATE_DIM = 15
HIGH_GRID_H = 21  # 4.0 m / 0.2 m + 1
HIGH_GRID_W = 21
HIGH_GRID_DIM = HIGH_GRID_H * HIGH_GRID_W  # 441
HIGH_OBS_DIM = HIGH_STATE_DIM + HIGH_GRID_DIM  # 456
HIGH_ACTION_DIM = 3


class RunningMeanStd(nn.Module):
    """온라인 관측 정규화기 (state_dict 및 TorchScript 배포에 자동 포함)."""

    def __init__(self, shape: int, eps: float = 1e-4, clip: float = 10.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))
        self.eps = float(eps)
        self.clip = float(clip)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        flat = x.reshape(-1, x.shape[-1]).float()
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot_count).clamp_min(1e-6))
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return out.clamp(-self.clip, self.clip)


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int, out_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ELU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    if out_act:
        layers.append(nn.ELU())
    return nn.Sequential(*layers)


class HistoryTerrainActorCritic(nn.Module):
    """50 Hz 하위 산지 보행용 Asymmetric Actor-Critic + CENet 추정기 + 로컬 스캔 인코더."""

    def __init__(
        self,
        prop_dim: int = PROP_DIM,
        history_steps: int = HISTORY_STEPS,
        scan_dim: int = SCAN_DIM,
        priv_dim: int = LOW_PRIV_OBS_DIM,
        action_dim: int = LOW_ACTION_DIM,
        est_vel_dim: int = EST_VEL_DIM,
        est_latent_dim: int = EST_LATENT_DIM,
        terrain_latent_dim: int = TERRAIN_LATENT_DIM,
        actor_hidden: tuple[int, ...] = (512, 256, 128),
        critic_hidden: tuple[int, ...] = (512, 256, 128),
        init_noise_std: float = 0.8,
        mask_terrain_scan: bool = False,
        enable_recon_head: bool = True,
    ) -> None:
        super().__init__()
        self.prop_dim = prop_dim
        self.history_steps = history_steps
        self.history_dim = prop_dim * history_steps
        self.scan_dim = scan_dim
        self.priv_dim = priv_dim
        self.action_dim = action_dim
        self.est_vel_dim = est_vel_dim
        self.est_latent_dim = est_latent_dim
        self.terrain_latent_dim = terrain_latent_dim
        self.mask_terrain_scan = bool(mask_terrain_scan)
        self.enable_recon_head = bool(enable_recon_head)

        # 관측 정규화기 (부품별 분리 정규화로 마스킹 및 스캔 열화 시 수치 안정성 보장)
        self.prop_norm = RunningMeanStd(prop_dim)
        self.scan_norm = RunningMeanStd(scan_dim)
        self.priv_norm = RunningMeanStd(priv_dim)

        # 1) CENet 스타일 고유수용성 히스토리 추정기: R^(10*45) -> v_hat(3) + z_prop(16)
        self.history_encoder = _build_mlp(self.history_dim, (256, 128), est_vel_dim + est_latent_dim, out_act=False)
        self.recon_head = _build_mlp(est_vel_dim + est_latent_dim, (64,), prop_dim) if enable_recon_head else None

        # 2) 로컬 지형 스캔 인코더: R^221 -> [128, 64] -> 32 (ELU)
        self.terrain_encoder = _build_mlp(scan_dim, (128, 64), terrain_latent_dim, out_act=True)

        # 3) Actor 본체: 45 + 3 + 16 + 32 = 96 -> 12
        fused_dim = prop_dim + est_vel_dim + est_latent_dim + terrain_latent_dim
        self.actor = _build_mlp(fused_dim, actor_hidden, action_dim, out_act=False)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(torch.log(torch.tensor(init_noise_std)))))

        # 4) Asymmetric Critic: fused(96) + priv(240) -> 1
        self.critic = _build_mlp(fused_dim + priv_dim, critic_hidden, 1, out_act=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        # 최종 정책 출력층은 작은 스케일로 초기화해 초반 폭발 방지
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)

    def set_mask_terrain_scan(self, masked: bool) -> None:
        self.mask_terrain_scan = bool(masked)

    def split_actor_obs(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o_t = obs[:, : self.prop_dim]
        h_end = self.prop_dim + self.history_dim
        hist = obs[:, self.prop_dim : h_end]
        scan = obs[:, h_end : h_end + self.scan_dim]
        return o_t, hist, scan

    @torch.no_grad()
    def update_normalizers(self, actor_obs: torch.Tensor, priv_obs: Optional[torch.Tensor] = None) -> None:
        o_t, _, scan = self.split_actor_obs(actor_obs)
        self.prop_norm.update(o_t)
        if not self.mask_terrain_scan:
            self.scan_norm.update(scan)
        if priv_obs is not None:
            self.priv_norm.update(priv_obs)

    def encode(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Actor 입력 분해 및 특징 추출 -> (fused_96, v_hat_3, z_prop_16, z_terrain_32)."""
        o_t, hist, scan = self.split_actor_obs(actor_obs)
        o_norm = self.prop_norm.normalize(o_t)

        # 히스토리 각 프레임에 동일한 prop_norm 적용
        hist_seq = hist.reshape(obs_b := actor_obs.shape[0], self.history_steps, self.prop_dim)
        hist_norm = self.prop_norm.normalize(hist_seq).reshape(obs_b, self.history_dim)
        est_out = self.history_encoder(hist_norm)
        v_hat = est_out[:, : self.est_vel_dim]
        z_prop = est_out[:, self.est_vel_dim :]

        if self.mask_terrain_scan:
            z_terrain = torch.zeros((obs_b, self.terrain_latent_dim), dtype=actor_obs.dtype, device=actor_obs.device)
        else:
            scan_norm = self.scan_norm.normalize(scan)
            z_terrain = self.terrain_encoder(scan_norm)

        fused = torch.cat((o_norm, v_hat, z_prop, z_terrain), dim=-1)
        return fused, v_hat, z_prop, z_terrain

    def act_inference(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """결정론적 추론 -> (action_mean (N, 12), v_hat (N, 3))."""
        fused, v_hat, _, _ = self.encode(actor_obs)
        return self.actor(fused), v_hat

    def act(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """확률적 행동 샘플링 -> (action, log_prob, mean, std)."""
        fused, _, _, _ = self.encode(actor_obs)
        mean = self.actor(fused)
        std = self.log_std.clamp(-4.0, 1.0).exp().expand_as(mean)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean, std

    def evaluate_critic(self, actor_obs: torch.Tensor, priv_obs: torch.Tensor) -> torch.Tensor:
        fused, _, _, _ = self.encode(actor_obs)
        p_norm = self.priv_norm.normalize(priv_obs)
        return self.critic(torch.cat((fused, p_norm), dim=-1)).squeeze(-1)

    def evaluate_actions(
        self,
        actor_obs: torch.Tensor,
        priv_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """PPO 업데이트용 평가 -> (values, log_prob, entropy, v_hat, z_prop)."""
        fused, v_hat, z_prop, _ = self.encode(actor_obs)
        mean = self.actor(fused)
        std = self.log_std.clamp(-4.0, 1.0).exp().expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        p_norm = self.priv_norm.normalize(priv_obs)
        values = self.critic(torch.cat((fused, p_norm), dim=-1)).squeeze(-1)
        return values, log_prob, entropy, v_hat, z_prop

    def compute_estimator_loss(
        self,
        v_hat: torch.Tensor,
        z_prop: torch.Tensor,
        true_lin_vel_b: torch.Tensor,
        next_prop_obs: Optional[torch.Tensor] = None,
        recon_coef: float = 0.05,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """보조 손실: L_est = MSE(v_hat, v_true) (+ 선택적 다음 프레임 복원 손실)."""
        vel_loss = F.mse_loss(v_hat, true_lin_vel_b)
        if self.recon_head is not None and next_prop_obs is not None:
            recon = self.recon_head(torch.cat((v_hat, z_prop), dim=-1))
            target = self.prop_norm.normalize(next_prop_obs).detach()
            recon_loss = F.mse_loss(recon, target)
            return vel_loss + recon_coef * recon_loss, vel_loss
        return vel_loss, vel_loss

    def export_jit_module(self) -> "LowLevelPolicyDeployModule":
        return LowLevelPolicyDeployModule(self).eval()


class LowLevelPolicyDeployModule(nn.Module):
    """TorchScript 내보내기 전용 순수 추론 모듈 (Isaac Lab 의존성 0)."""

    def __init__(self, ac: HistoryTerrainActorCritic) -> None:
        super().__init__()
        self.prop_dim = int(ac.prop_dim)
        self.history_steps = int(ac.history_steps)
        self.history_dim = int(ac.history_dim)
        self.scan_dim = int(ac.scan_dim)
        self.est_vel_dim = int(ac.est_vel_dim)
        self.terrain_latent_dim = int(ac.terrain_latent_dim)
        self.mask_terrain_scan = bool(ac.mask_terrain_scan)

        self.register_buffer("prop_mean", ac.prop_norm.mean.detach().clone())
        self.register_buffer("prop_std", torch.sqrt(ac.prop_norm.var.detach().clone() + ac.prop_norm.eps))
        self.register_buffer("scan_mean", ac.scan_norm.mean.detach().clone())
        self.register_buffer("scan_std", torch.sqrt(ac.scan_norm.var.detach().clone() + ac.scan_norm.eps))
        self.clip = float(ac.prop_norm.clip)

        self.history_encoder = ac.history_encoder
        self.terrain_encoder = ac.terrain_encoder
        self.actor = ac.actor

    def forward(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """actor_obs (N, 716) -> (action (N, 12), v_hat (N, 3))."""
        b = actor_obs.shape[0]
        o_t = actor_obs[:, : self.prop_dim]
        h_end = self.prop_dim + self.history_dim
        hist = actor_obs[:, self.prop_dim : h_end]
        scan = actor_obs[:, h_end : h_end + self.scan_dim]

        o_norm = ((o_t - self.prop_mean) / self.prop_std).clamp(-self.clip, self.clip)
        hist_seq = hist.reshape(b, self.history_steps, self.prop_dim)
        hist_norm = ((hist_seq - self.prop_mean) / self.prop_std).clamp(-self.clip, self.clip).reshape(b, self.history_dim)

        est_out = self.history_encoder(hist_norm)
        v_hat = est_out[:, : self.est_vel_dim]
        z_prop = est_out[:, self.est_vel_dim :]

        if self.mask_terrain_scan:
            z_terrain = torch.zeros((b, self.terrain_latent_dim), dtype=actor_obs.dtype, device=actor_obs.device)
        else:
            scan_norm = ((scan - self.scan_mean) / self.scan_std).clamp(-self.clip, self.clip)
            z_terrain = self.terrain_encoder(scan_norm)

        fused = torch.cat((o_norm, v_hat, z_prop, z_terrain), dim=-1)
        action = self.actor(fused)
        return action, v_hat


class HighLevelNavActorCritic(nn.Module):
    """10 Hz 상위 산지 목표 주행 정책: 2D CNN (거시 경사 제거 2.5D 단차 맵) + 상태 MLP."""

    def __init__(
        self,
        state_dim: int = HIGH_STATE_DIM,
        grid_h: int = HIGH_GRID_H,
        grid_w: int = HIGH_GRID_W,
        cnn_latent_dim: int = 64,
        action_dim: int = HIGH_ACTION_DIM,
        cmd_low: tuple[float, float, float] = (-0.50, -0.30, -0.80),
        cmd_high: tuple[float, float, float] = (0.80, 0.30, 0.80),
        init_noise_std: float = 0.4,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.grid_dim = grid_h * grid_w
        self.action_dim = action_dim

        self.state_norm = RunningMeanStd(state_dim)
        self.register_buffer("cmd_mid", torch.tensor([(lo + hi) * 0.5 for lo, hi in zip(cmd_low, cmd_high)], dtype=torch.float32))
        self.register_buffer("cmd_half", torch.tensor([(hi - lo) * 0.5 for lo, hi in zip(cmd_low, cmd_high)], dtype=torch.float32))

        self.map_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64 * 4, cnn_latent_dim),
            nn.ELU(),
        )
        fused = state_dim + cnn_latent_dim
        self.actor = _build_mlp(fused, (256, 128), action_dim, out_act=False)
        self.critic = _build_mlp(fused, (256, 128), 1, out_act=False)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(torch.log(torch.tensor(init_noise_std)))))

    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        state = self.state_norm.normalize(obs[:, : self.state_dim])
        grid = obs[:, self.state_dim : self.state_dim + self.grid_dim].reshape(-1, 1, self.grid_h, self.grid_w)
        grid = grid.clamp(-1.5, 1.5)
        map_feat = self.map_cnn(grid)
        return torch.cat((state, map_feat), dim=-1)

    @torch.no_grad()
    def update_normalizers(self, obs: torch.Tensor) -> None:
        self.state_norm.update(obs[:, : self.state_dim])

    def raw_to_cmd(self, raw_action: torch.Tensor) -> torch.Tensor:
        return self.cmd_mid + self.cmd_half * torch.tanh(raw_action)

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.raw_to_cmd(self.actor(self._encode(obs)))

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._encode(obs)
        mean = self.actor(feat)
        std = self.log_std.clamp(-4.0, 0.5).exp().expand_as(mean)
        dist = Normal(mean, std)
        raw_action = dist.sample()
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        return raw_action, log_prob, self.raw_to_cmd(raw_action)

    def evaluate_critic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self._encode(obs)).squeeze(-1)

    def evaluate_actions(
        self, obs: torch.Tensor, raw_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._encode(obs)
        mean = self.actor(feat)
        std = self.log_std.clamp(-4.0, 0.5).exp().expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(raw_actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic(feat).squeeze(-1)
        return values, log_prob, entropy

    def export_jit_module(self) -> "HighLevelPolicyDeployModule":
        return HighLevelPolicyDeployModule(self).eval()


class HighLevelPolicyDeployModule(nn.Module):
    """TorchScript 내보내기 전용 상위 10 Hz 정책 모듈."""

    def __init__(self, ac: HighLevelNavActorCritic) -> None:
        super().__init__()
        self.state_dim = int(ac.state_dim)
        self.grid_h = int(ac.grid_h)
        self.grid_w = int(ac.grid_w)
        self.grid_dim = int(ac.grid_dim)
        self.clip = float(ac.state_norm.clip)

        self.register_buffer("state_mean", ac.state_norm.mean.detach().clone())
        self.register_buffer("state_std", torch.sqrt(ac.state_norm.var.detach().clone() + ac.state_norm.eps))
        self.register_buffer("cmd_mid", ac.cmd_mid.detach().clone())
        self.register_buffer("cmd_half", ac.cmd_half.detach().clone())
        self.map_cnn = ac.map_cnn
        self.actor = ac.actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        state = ((obs[:, : self.state_dim] - self.state_mean) / self.state_std).clamp(-self.clip, self.clip)
        grid = obs[:, self.state_dim : self.state_dim + self.grid_dim].reshape(-1, 1, self.grid_h, self.grid_w).clamp(-1.5, 1.5)
        feat = torch.cat((state, self.map_cnn(grid)), dim=-1)
        return self.cmd_mid + self.cmd_half * torch.tanh(self.actor(feat))


@dataclass
class PPOHyperParams:
    learning_rate: float = 1.0e-3
    clip_param: float = 0.2
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.005
    est_loss_coef: float = 1.0
    recon_loss_coef: float = 0.05
    gamma: float = 0.99
    lam: float = 0.95
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    max_grad_norm: float = 1.0
    desired_kl: float = 0.01
    lr_min: float = 1.0e-5
    lr_max: float = 1.0e-2


class RolloutBuffer:
    """On-policy Rollout 저장소 (하위 Asymmetric + 보조 추정 / 상위 공통 지원)."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        priv_dim: int = 0,
        track_estimator: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.priv_dim = priv_dim
        self.track_estimator = track_estimator

        self.obs = torch.zeros((num_steps, num_envs, obs_dim), device=self.device)
        self.priv_obs = torch.zeros((num_steps, num_envs, priv_dim), device=self.device) if priv_dim > 0 else None
        self.actions = torch.zeros((num_steps, num_envs, action_dim), device=self.device)
        self.log_probs = torch.zeros((num_steps, num_envs), device=self.device)
        self.rewards = torch.zeros((num_steps, num_envs), device=self.device)
        self.dones = torch.zeros((num_steps, num_envs), device=self.device)
        self.values = torch.zeros((num_steps, num_envs), device=self.device)
        self.returns = torch.zeros((num_steps, num_envs), device=self.device)
        self.advantages = torch.zeros((num_steps, num_envs), device=self.device)

        self.true_lin_vel = torch.zeros((num_steps, num_envs, 3), device=self.device) if track_estimator else None
        self.next_prop = torch.zeros((num_steps, num_envs, PROP_DIM), device=self.device) if track_estimator else None
        self.step = 0

    def add(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        values: torch.Tensor,
        priv_obs: Optional[torch.Tensor] = None,
        true_lin_vel: Optional[torch.Tensor] = None,
        next_prop: Optional[torch.Tensor] = None,
    ) -> None:
        t = self.step
        self.obs[t].copy_(obs)
        self.actions[t].copy_(actions)
        self.log_probs[t].copy_(log_probs)
        self.rewards[t].copy_(rewards)
        self.dones[t].copy_(dones.float())
        self.values[t].copy_(values)
        if self.priv_obs is not None and priv_obs is not None:
            self.priv_obs[t].copy_(priv_obs)
        if self.true_lin_vel is not None and true_lin_vel is not None:
            self.true_lin_vel[t].copy_(true_lin_vel)
        if self.next_prop is not None and next_prop is not None:
            self.next_prop[t].copy_(next_prop)
        self.step += 1

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        adv = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.num_steps)):
            next_val = last_values if t == self.num_steps - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_val * not_done - self.values[t]
            adv = delta + gamma * lam * not_done * adv
            self.returns[t] = adv + self.values[t]
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def clear(self) -> None:
        self.step = 0


class MountainPPOUpdater:
    """PPO + 보조 속도 추정 손실 통합 업데이트기 (하위/상위 공용)."""

    def __init__(self, policy: nn.Module, cfg: Optional[PPOHyperParams] = None) -> None:
        self.policy = policy
        self.cfg = cfg or PPOHyperParams()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.learning_rate)
        self.lr = self.cfg.learning_rate

    def update(self, buf: RolloutBuffer) -> dict[str, float]:
        is_low = isinstance(self.policy, HistoryTerrainActorCritic)
        total_samples = buf.num_steps * buf.num_envs
        batch_size = max(1, total_samples // self.cfg.num_mini_batches)

        obs_flat = buf.obs.reshape(total_samples, -1)
        act_flat = buf.actions.reshape(total_samples, -1)
        old_lp_flat = buf.log_probs.reshape(total_samples)
        ret_flat = buf.returns.reshape(total_samples)
        adv_flat = buf.advantages.reshape(total_samples)
        val_flat = buf.values.reshape(total_samples)
        priv_flat = buf.priv_obs.reshape(total_samples, -1) if buf.priv_obs is not None else None
        vel_flat = buf.true_lin_vel.reshape(total_samples, 3) if buf.true_lin_vel is not None else None
        next_prop_flat = buf.next_prop.reshape(total_samples, PROP_DIM) if buf.next_prop is not None else None

        mean_surr = 0.0
        mean_val = 0.0
        mean_ent = 0.0
        mean_est = 0.0
        mean_kl = 0.0
        n_updates = 0

        for _ in range(self.cfg.num_learning_epochs):
            perm = torch.randperm(total_samples, device=obs_flat.device)
            for start in range(0, total_samples, batch_size):
                idx = perm[start : start + batch_size]
                if is_low:
                    assert priv_flat is not None
                    values, new_lp, entropy, v_hat, z_prop = self.policy.evaluate_actions(
                        obs_flat[idx], priv_flat[idx], act_flat[idx]
                    )
                else:
                    values, new_lp, entropy = self.policy.evaluate_actions(obs_flat[idx], act_flat[idx])
                    v_hat = z_prop = None

                log_ratio = (new_lp - old_lp_flat[idx]).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                surr1 = -adv_flat[idx] * ratio
                surr2 = -adv_flat[idx] * ratio.clamp(1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param)
                surr_loss = torch.maximum(surr1, surr2).mean()

                # Clipped value loss
                val_clipped = val_flat[idx] + (values - val_flat[idx]).clamp(-self.cfg.clip_param, self.cfg.clip_param)
                val_loss = torch.maximum((values - ret_flat[idx]).square(), (val_clipped - ret_flat[idx]).square()).mean()

                ent_loss = entropy.mean()
                loss = surr_loss + self.cfg.value_loss_coef * val_loss - self.cfg.entropy_coef * ent_loss

                est_vel_val = 0.0
                if is_low and vel_flat is not None and v_hat is not None and z_prop is not None:
                    est_total, est_vel = self.policy.compute_estimator_loss(
                        v_hat,
                        z_prop,
                        vel_flat[idx],
                        next_prop_flat[idx] if next_prop_flat is not None else None,
                        recon_coef=self.cfg.recon_loss_coef,
                    )
                    loss = loss + self.cfg.est_loss_coef * est_total
                    est_vel_val = float(est_vel.item())

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                if self.cfg.desired_kl > 0.0:
                    if approx_kl > self.cfg.desired_kl * 2.0:
                        self.lr = max(self.cfg.lr_min, self.lr / 1.5)
                    elif approx_kl < self.cfg.desired_kl * 0.5:
                        self.lr = min(self.cfg.lr_max, self.lr * 1.5)
                    for g in self.optimizer.param_groups:
                        g["lr"] = self.lr

                mean_surr += float(surr_loss.item())
                mean_val += float(val_loss.item())
                mean_ent += float(ent_loss.item())
                mean_est += est_vel_val
                mean_kl += approx_kl
                n_updates += 1

        buf.clear()
        denom = max(1, n_updates)
        return {
            "loss_surrogate": mean_surr / denom,
            "loss_value": mean_val / denom,
            "entropy": mean_ent / denom,
            "loss_est_vel": mean_est / denom,
            "approx_kl": mean_kl / denom,
            "learning_rate": self.lr,
        }
