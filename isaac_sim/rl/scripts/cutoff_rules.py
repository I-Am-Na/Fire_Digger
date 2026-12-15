"""Phase 1~5 Hard Cutoff 정량 판정기 및 TRAINING_REPORT.md 실시간 누적 로거 (Isaac Lab 독립)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class CutoffResult:
    phase: int
    passed: bool
    checks: dict[str, dict[str, Any]]
    debug_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "passed": self.passed,
            "checks": self.checks,
            "debug_hint": self.debug_hint,
        }


def evaluate_phase_cutoff(phase: int, metrics: dict[str, float]) -> CutoffResult:
    """각 Phase의 명세 통과 기준(Hard Cutoff)을 엄격히 판정한다."""
    if phase == 1:
        vel_err = float(metrics.get("mean_vel_error_mps", 999.0))
        surv = float(metrics.get("survival_rate", 0.0))
        checks = {
            "mean_vel_error_mps": {"value": vel_err, "limit": "<= 0.15", "ok": vel_err <= 0.15},
            "survival_rate": {"value": surv, "limit": ">= 0.95", "ok": surv >= 0.95},
        }
        hint = (
            "경사면에서 주저앉거나 뒤로 구르면 slope_aligned_orientation_l2의 평면 법선 부호/좌표계 변환 "
            "또는 Spot PD 게인(stiffness/damping) 및 action_scale을 점검하세요."
        )
    elif phase == 2:
        lvl = float(metrics.get("mean_terrain_level", 0.0))
        surv = float(metrics.get("level7_survival_rate", 0.0))
        checks = {
            "mean_terrain_level": {"value": lvl, "limit": ">= 7.0", "ok": lvl >= 7.0},
            "level7_survival_rate": {"value": surv, "limit": ">= 0.90", "ok": surv >= 0.90},
        }
        hint = (
            "그루터기 앞에서 얼어붙으면 충돌/스침 페널티 대비 track_lin_vel 또는 swing_foot_clearance 보상을 조정하고, "
            "배 걸림이 반복되면 직하방 0.55×0.55 m 패치 크기와 80% 분위수 가중치를 점검하세요."
        )
    elif phase == 3:
        surv = float(metrics.get("low_friction_level7_survival_rate", 0.0))
        chatter = float(metrics.get("joint_chatter_rms", 999.0))
        checks = {
            "low_friction_level7_survival_rate": {"value": surv, "limit": ">= 0.85", "ok": surv >= 0.85},
            "joint_chatter_rms": {"value": chatter, "limit": "<= 0.35", "ok": chatter <= 0.35},
        }
        hint = (
            "저마찰(μ=0.25)에서 슬립·발진이 발생하면 action_rate_l2 / joint_acc_l2 가중치를 높이고, "
            "Phase 3 학습률과 스캔 결측 대체(직전 유효값) 동작을 점검하세요."
        )
    elif phase == 4:
        coll = float(metrics.get("fatal_collision_rate", 1.0))
        reach = float(metrics.get("goal_reach_rate", 0.0))
        checks = {
            "fatal_collision_rate": {"value": coll, "limit": "<= 0.05", "ok": coll <= 0.05},
            "goal_reach_rate": {"value": reach, "limit": ">= 0.85", "ok": reach >= 0.85},
        }
        hint = (
            "나무·대바위 충돌률이 높으면 obstacle_clearance_penalty(단차 > 0.25 m, 반경 0.65 m) 가중치와 "
            "detrended 2.5D 단차 맵 해상도를 점검하세요."
        )
    elif phase == 5:
        reach = float(metrics.get("goal_reach_rate", 0.0))
        coll = float(metrics.get("fatal_collision_rate", 1.0))
        checks = {
            "goal_reach_rate": {"value": reach, "limit": ">= 0.90", "ok": reach >= 0.90},
            "fatal_collision_rate": {"value": coll, "limit": "<= 0.05", "ok": coll <= 0.05},
        }
        hint = (
            "FSM 결합 후에도 도달률이 90% 미만이면 StuckEscapeFSM의 변위 임계값(0.10 m)과 "
            "후진(1.5 s)·회전(1.0 s) 시간을 점검하세요."
        )
    else:
        raise ValueError(f"Unsupported phase: {phase}")

    passed = all(c["ok"] for c in checks.values())
    return CutoffResult(phase=phase, passed=passed, checks=checks, debug_hint="" if passed else hint)


def append_training_report(
    report_path: str | Path,
    phase: int,
    title: str,
    metrics: dict[str, Any],
    cutoff: CutoffResult,
    checkpoint_path: str = "",
    extra_notes: str = "",
) -> None:
    """TRAINING_REPORT.md에 Phase별 정량 검증 결과를 누적 기록한다."""
    path = Path(report_path)
    if not path.exists():
        path.write_text(
            "# Fire_Digger Mountain Hierarchical RL — TRAINING REPORT\n\n"
            "대상 로봇: **Boston Dynamics Spot + 접힌 Spot Arm & 4발 갈퀴 (12-DOF, 24.775 kg, h_target=0.55 m)**  \n"
            "타겟 GPU: **RTX 5060 (8 GB VRAM, 기본 num_envs=1024)**  \n"
            "실제 검증 맵: `isaac_sim/postfire_world_refined/` (최대 경사 24.3°, 돌·통나무·그루터기·낙엽)\n\n"
            "---\n\n",
            encoding="utf-8",
        )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    status = "PASS" if cutoff.passed else "FAIL (재학습 필요)"
    lines = [
        f"## [Phase {phase}] {title} — **{status}** ({ts})\n",
        f"- **Checkpoint:** `{checkpoint_path}`\n" if checkpoint_path else "",
        "\n| 지표 | 측정값 | 기준 | 판정 |\n| :--- | :---: | :---: | :---: |\n",
    ]
    for k, c in cutoff.checks.items():
        mark = "PASS" if c["ok"] else "FAIL"
        lines.append(f"| `{k}` | `{c['value']:.4f}` | `{c['limit']}` | **{mark}** |\n")

    # 추가 진단 지표 (종료 링크별 카운트, FSM 통계, 실제 맵 지표 등)
    diag_keys = [k for k in metrics.keys() if k not in cutoff.checks]
    if diag_keys:
        lines.append("\n**상세 진단 지표:**\n")
        for k in diag_keys:
            v = metrics[k]
            v_str = f"{v:.4f}" if isinstance(v, float) else str(v)
            lines.append(f"- `{k}`: `{v_str}`\n")

    if not cutoff.passed and cutoff.debug_hint:
        lines.append(f"\n> **디버깅 지침:** {cutoff.debug_hint}\n")
    if extra_notes:
        lines.append(f"\n{extra_notes}\n")
    lines.append("\n---\n\n")

    with path.open("a", encoding="utf-8") as f:
        f.write("".join(lines))

    # 기계 판독용 JSON 로그 병행 저장
    json_path = path.with_suffix(".jsonl")
    record = {
        "timestamp": ts,
        "phase": phase,
        "title": title,
        "checkpoint": checkpoint_path,
        "metrics": metrics,
        "cutoff": cutoff.to_dict(),
    }
    with json_path.open("a", encoding="utf-8") as jf:
        jf.write(json.dumps(record, ensure_ascii=False) + "\n")
