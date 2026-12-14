"""TorchScript 정책 내보내기 및 Isaac Lab 독립 배포 검증 스크립트 (Phase 5 완료 산출물).

출력 아티팩트 (isaac_sim/rl/exported/):
- policy_low_50hz_jit.pt   : 50 Hz 하위 산지 보행 TorchScript 정책 (정규화 내장)
- policy_high_10hz_jit.pt  : 10 Hz 상위 산지 목표 주행 TorchScript 정책 (정규화 내장)
- deploy_manifest.json     : 관절 순서, 기본 자세, 속도 제한, FSM 설정 및 단독 추론 실행 명령어
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from models.deploy_controller import MountainDeployController, SPOT_DEFAULT_JOINT_POS  # noqa: E402
from models.history_terrain_ppo import (  # noqa: E402
    HIGH_OBS_DIM,
    HighLevelNavActorCritic,
    HistoryTerrainActorCritic,
    LOW_ACTOR_OBS_DIM,
)


def export_policies(
    low_ckpt: Path | None,
    high_ckpt: Path | None,
    out_dir: Path,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}

    # 1) 하위 50 Hz 정책 TorchScript 내보내기
    low_ac = HistoryTerrainActorCritic(mask_terrain_scan=False).eval()
    if low_ckpt is not None and low_ckpt.is_file():
        data = torch.load(str(low_ckpt), map_location="cpu")
        low_ac.load_state_dict(data["model_state_dict"] if "model_state_dict" in data else data)
    low_deploy = low_ac.export_jit_module().cpu().eval()
    low_jit = torch.jit.script(low_deploy)
    low_path = out_dir / "policy_low_50hz_jit.pt"
    low_jit.save(str(low_path))
    exported["policy_low_50hz_jit"] = str(low_path)

    # 정합성 검증
    probe_low = torch.randn(4, LOW_ACTOR_OBS_DIM)
    with torch.no_grad():
        a_ref, v_ref = low_deploy(probe_low)
        a_jit, v_jit = torch.jit.load(str(low_path))(probe_low)
    torch.testing.assert_close(a_ref, a_jit, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v_ref, v_jit, atol=1e-5, rtol=1e-5)

    # 2) 상위 10 Hz 정책 TorchScript 내보내기
    high_ac = HighLevelNavActorCritic().eval()
    if high_ckpt is not None and high_ckpt.is_file():
        data = torch.load(str(high_ckpt), map_location="cpu")
        high_ac.load_state_dict(data["model_state_dict"] if "model_state_dict" in data else data)
    high_deploy = high_ac.export_jit_module().cpu().eval()
    high_jit = torch.jit.script(high_deploy)
    high_path = out_dir / "policy_high_10hz_jit.pt"
    high_jit.save(str(high_path))
    exported["policy_high_10hz_jit"] = str(high_path)

    probe_high = torch.randn(4, HIGH_OBS_DIM)
    with torch.no_grad():
        c_ref = high_deploy(probe_high)
        c_jit = torch.jit.load(str(high_path))(probe_high)
    torch.testing.assert_close(c_ref, c_jit, atol=1e-5, rtol=1e-5)

    # 3) 배포 매니페스트 JSON
    manifest = {
        "robot": "Boston Dynamics Spot + Stowed Spot Arm & 4-Tooth Rake (12-DOF, 24.775 kg)",
        "control_hz": {"physics": 200, "low_level": 50, "high_level": 10, "fsm": 10},
        "default_joint_pos": SPOT_DEFAULT_JOINT_POS.tolist(),
        "action_scale": 0.25,
        "low_obs_dim": LOW_ACTOR_OBS_DIM,
        "high_obs_dim": HIGH_OBS_DIM,
        "files": exported,
        "standalone_verify_cmd": f"python3 {Path(__file__).name} --verify_only --out_dir {out_dir}",
    }
    manifest_path = out_dir / "deploy_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    exported["manifest"] = str(manifest_path)
    return exported


def verify_standalone_inference(out_dir: Path, steps: int = 100) -> dict[str, float]:
    """Isaac Lab 없이 TorchScript 배포본 + SafetyLimiter + StuckEscapeFSM 추론 지연시간/동작 검증."""
    ctrl = MountainDeployController.from_jit(
        low_jit_path=out_dir / "policy_low_50hz_jit.pt",
        high_jit_path=out_dir / "policy_high_10hz_jit.pt",
    )
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for i in range(steps):
        res = ctrl.step_autonomous(
            goal_rel_dist_cos_sin=np.array([0.6, 1.0, 0.0], dtype=np.float32),
            detrended_step_grid_21x21=np.zeros((21, 21), dtype=np.float32),
            ang_vel_b=np.zeros(3, dtype=np.float32),
            projected_gravity_b=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            joint_pos=SPOT_DEFAULT_JOINT_POS.copy(),
            joint_vel=np.zeros(12, dtype=np.float32),
            local_height_scan=rng.normal(0.0, 0.01, size=221).astype(np.float32),
            root_pos_xy=(0.01 * i, 0.0),
            tilt_deg=5.0,
        )
        assert res["target_joint_pos"].shape == (12,)
        assert np.all(np.isfinite(res["target_joint_pos"]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"steps": steps, "mean_step_ms": elapsed_ms / steps, "hz_capable": 1000.0 / (elapsed_ms / steps)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fire_Digger 산지 RL TorchScript 내보내기 및 단독 검증")
    parser.add_argument("--low_ckpt", type=Path, default=RL_DIR / "checkpoints" / "phase3_low_level_final.pt")
    parser.add_argument("--high_ckpt", type=Path, default=RL_DIR / "checkpoints" / "phase4_high_level_final.pt")
    parser.add_argument("--out_dir", type=Path, default=RL_DIR / "exported")
    parser.add_argument("--verify_only", action="store_true", help="이미 내보낸 JIT만 CPU 단독 검증")
    args = parser.parse_args()

    if not args.verify_only:
        paths = export_policies(
            args.low_ckpt if args.low_ckpt.is_file() else None,
            args.high_ckpt if args.high_ckpt.is_file() else None,
            args.out_dir,
        )
        print("[export_deploy] 내보내기 완료:", json.dumps(paths, indent=2, ensure_ascii=False))

    bench = verify_standalone_inference(args.out_dir)
    print(
        f"[export_deploy] CPU 단독 추론 검증 OK: {bench['mean_step_ms']:.2f} ms/step "
        f"(~{bench['hz_capable']:.0f} Hz 가능, 요구 50 Hz)"
    )


if __name__ == "__main__":
    main()
