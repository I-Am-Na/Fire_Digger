# Fire_Digger Mountain Hierarchical RL — TRAINING REPORT

대상 로봇: **Boston Dynamics Spot + 접힌 Spot Arm & 4발 갈퀴 (12-DOF, 24.775 kg, h_target=0.55 m)**  
타겟 GPU: **RTX 5060 (8 GB VRAM, 기본 num_envs=1024)**  
실제 검증 맵: `isaac_sim/postfire_world_refined/` (최대 경사 24.3°, 돌·통나무·그루터기·낙엽)

---

## [Phase 1] Eval (Curriculum | 500 eps) — **FAIL (재학습 필요)** (2026-12-14 08:52:21 UTC)
- **Checkpoint:** `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/phase1_best.pt`

| 지표 | 측정값 | 기준 | 판정 |
| :--- | :---: | :---: | :---: |
| `mean_vel_error_mps` | `0.3344` | `<= 0.15` | **FAIL** |
| `survival_rate` | `0.5420` | `>= 0.95` | **FAIL** |

**상세 진단 지표:**
- `episodes`: `500`
- `level7_survival_rate`: `0.5420`
- `low_friction_level7_survival_rate`: `0.5420`
- `mean_terrain_level`: `7.0000`
- `joint_chatter_rms`: `0.1617`
- `term_body_hits`: `224`
- `term_thigh_hits`: `160`
- `term_tilt_hits`: `2`
- `mean_foot_rel_h_at_done_m`: `0.0493`

> **디버깅 지침:** 경사면에서 주저앉거나 뒤로 구르면 slope_aligned_orientation_l2의 평면 법선 부호/좌표계 변환 또는 Spot PD 게인(stiffness/damping) 및 action_scale을 점검하세요.

---

