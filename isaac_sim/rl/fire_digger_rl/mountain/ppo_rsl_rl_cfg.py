"""Phase 1~4 계층형 산지 PPO 하이퍼파라미터 및 단계별 Hard Cutoff 기준 정의."""

from __future__ import annotations

from dataclasses import dataclass

from models.history_terrain_ppo import PPOHyperParams


@dataclass(frozen=True)
class PhaseSpec:
    phase: int
    name: str
    task_id: str
    default_iterations: int
    num_steps_per_env: int
    mask_terrain_scan: bool
    ppo: PPOHyperParams
    checkpoint_name: str
    cutoff_desc: str


PHASE_SPECS: dict[int, PhaseSpec] = {
    1: PhaseSpec(
        phase=1,
        name="Phase 1: 기저 경사면 고유수용성 보행 (z_terrain=0 마스킹)",
        task_id="FireDigger-Mountain-Spot-Phase1-v0",
        default_iterations=1500,
        num_steps_per_env=24,
        mask_terrain_scan=True,
        ppo=PPOHyperParams(
            learning_rate=1.0e-3,
            entropy_coef=0.008,
            est_loss_coef=1.5,
            recon_loss_coef=0.05,
            num_learning_epochs=5,
            num_mini_batches=4,
        ),
        checkpoint_name="phase1_best.pt",
        cutoff_desc="20° 경사 전방향 속도 오차 <= 0.15 m/s, 20s 생존율 >= 95%",
    ),
    2: PhaseSpec(
        phase=2,
        name="Phase 2: 그루터기·바위 인지 보행 커리큘럼 (Level 0~9)",
        task_id="FireDigger-Mountain-Spot-Phase2-v0",
        default_iterations=3000,
        num_steps_per_env=24,
        mask_terrain_scan=False,
        ppo=PPOHyperParams(
            learning_rate=5.0e-4,
            entropy_coef=0.005,
            est_loss_coef=1.0,
            recon_loss_coef=0.05,
            num_learning_epochs=5,
            num_mini_batches=4,
        ),
        checkpoint_name="phase2_best.pt",
        cutoff_desc="평균 도달 레벨 >= 7.0, Level 7 고정 생존율 >= 90%",
    ),
    3: PhaseSpec(
        phase=3,
        name="Phase 3: 저마찰(0.25) 슬립 & 센서 노이즈/지연 강건화",
        task_id="FireDigger-Mountain-Spot-Phase3-v0",
        default_iterations=1000,
        num_steps_per_env=24,
        mask_terrain_scan=False,
        ppo=PPOHyperParams(
            learning_rate=3.0e-4,
            entropy_coef=0.003,
            est_loss_coef=1.0,
            recon_loss_coef=0.05,
            num_learning_epochs=5,
            num_mini_batches=4,
        ),
        checkpoint_name="phase3_low_level_final.pt",
        cutoff_desc="μ=0.25 + 스캔 노이즈 Level 7 생존율 >= 85%, 관절 고주파 발진 없음",
    ),
    4: PhaseSpec(
        phase=4,
        name="Phase 4: 나무·대바위 회피 상위 10 Hz 목표 주행",
        task_id="FireDigger-Mountain-Spot-HighNav-v0",
        default_iterations=2000,
        num_steps_per_env=24,
        mask_terrain_scan=False,
        ppo=PPOHyperParams(
            learning_rate=3.0e-4,
            entropy_coef=0.005,
            est_loss_coef=0.0,
            recon_loss_coef=0.0,
            num_learning_epochs=5,
            num_mini_batches=4,
        ),
        checkpoint_name="phase4_high_level_final.pt",
        cutoff_desc="치명 충돌률 <= 5%, 목표 반경 0.5 m 도달률 >= 85% (순수 정책)",
    ),
}


def recommend_num_envs_for_vram_gb(vram_gb: float, is_high_level: bool = False) -> int:
    """명세 0절 VRAM 기반 num_envs 자동 산정 (RTX 5060 8GB -> 1024 / 상위 512)."""
    if vram_gb >= 23.0:
        base = 4096
    elif vram_gb >= 11.5:
        base = 2048
    else:
        base = 1024
    # Phase 4는 2개의 RayCaster + 나무 메쉬가 추가되므로 메모리 안전 마진 적용
    return max(256, base // 2) if is_high_level else base
