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

## [Phase 1] Eval (Curriculum | 500 eps) — **FAIL (재학습 필요)** (2026-12-14 09:04:10 UTC)
- **Checkpoint:** `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/phase1_last.pt`

| 지표 | 측정값 | 기준 | 판정 |
| :--- | :---: | :---: | :---: |
| `mean_vel_error_mps` | `0.2118` | `<= 0.15` | **FAIL** |
| `survival_rate` | `0.2820` | `>= 0.95` | **FAIL** |

**상세 진단 지표:**
- `episodes`: `500`
- `level7_survival_rate`: `0.2820`
- `low_friction_level7_survival_rate`: `0.2820`
- `mean_terrain_level`: `7.0000`
- `joint_chatter_rms`: `0.2465`
- `term_body_hits`: `310`
- `term_thigh_hits`: `307`
- `term_tilt_hits`: `18`
- `mean_foot_rel_h_at_done_m`: `0.0688`

> **디버깅 지침:** 경사면에서 주저앉거나 뒤로 구르면 slope_aligned_orientation_l2의 평면 법선 부호/좌표계 변환 또는 Spot PD 게인(stiffness/damping) 및 action_scale을 점검하세요.

---

## [Phase 1] Eval (Curriculum | 500 eps) — **FAIL (재학습 필요)** (2026-12-14 09:58:34 UTC)
- **Checkpoint:** `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/phase1_best.pt`

| 지표 | 측정값 | 기준 | 판정 |
| :--- | :---: | :---: | :---: |
| `mean_vel_error_mps` | `0.1961` | `<= 0.15` | **FAIL** |
| `survival_rate` | `0.5560` | `>= 0.95` | **FAIL** |

**상세 진단 지표:**
- `episodes`: `500`
- `level7_survival_rate`: `0.5560`
- `low_friction_level7_survival_rate`: `0.5560`
- `mean_terrain_level`: `7.0000`
- `joint_chatter_rms`: `0.2652`
- `term_body_hits`: `212`
- `term_thigh_hits`: `191`
- `term_tilt_hits`: `1`
- `mean_foot_rel_h_at_done_m`: `0.0503`

> **디버깅 지침:** 경사면에서 주저앉거나 뒤로 구르면 slope_aligned_orientation_l2의 평면 법선 부호/좌표계 변환 또는 Spot PD 게인(stiffness/damping) 및 action_scale을 점검하세요.

---

## [Phase 1] Eval (Curriculum | 500 eps) — **FAIL (재학습 필요)** (2026-12-14 10:49:44 UTC)
- **Checkpoint:** `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/phase1_best.pt`

| 지표 | 측정값 | 기준 | 판정 |
| :--- | :---: | :---: | :---: |
| `mean_vel_error_mps` | `0.1877` | `<= 0.15` | **FAIL** |
| `survival_rate` | `0.9087` | `>= 0.95` | **FAIL** |

**상세 진단 지표:**
- `episodes`: `515`
- `level7_survival_rate`: `0.9087`
- `low_friction_level7_survival_rate`: `0.9087`
- `mean_terrain_level`: `7.0000`
- `joint_chatter_rms`: `0.1871`
- `term_body_hits`: `38`
- `term_thigh_hits`: `38`
- `term_tilt_hits`: `3`
- `mean_foot_rel_h_at_done_m`: `0.0430`

> **디버깅 지침:** 경사면에서 주저앉거나 뒤로 구르면 slope_aligned_orientation_l2의 평면 법선 부호/좌표계 변환 또는 Spot PD 게인(stiffness/damping) 및 action_scale을 점검하세요.

---


## [SpotVision Real Scene] postfire_world_refined (2500 iters | 278 eps) (2026-12-15 00:21:23 UTC)
- **Checkpoint:** `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/spot_vision_phase2_last.pt` (iter 2500)
- **Best Backup:** `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/spot_vision_phase2_83pct_backup.pt` (iter 840)
- **Video:** `/home/rokey/Fire_Digger/isaac_sim/rl/videos/spot_vision_phase2_20261214_221947.mp4`

| 지표 | 측정값 |
| :--- | :---: |
| `vel_err` | `0.1303 m/s` |
| `survival_rate (excl. out_of_bounds)` | `0.8274` (`187/226`) |
| `survival_rate (all)` | `0.6727` (`187/278`) |
| `body / thigh / tilt / oob` | `29 / 31 / 1 / 52` |

---


## [Curriculum Phase 1] 평지 시도 1 — **PASS** (2026-12-15 11:09:32)
- 상세 보고서: `/home/rokey/Fire_Digger/isaac_sim/rl/reports/curriculum/20261215_110358/phase1_a1.md`
- 영상: `/home/rokey/Fire_Digger/isaac_sim/rl/videos/curriculum_20261215_110358_phase1_a1.mp4`

| 지표 | 측정값 | 기준 | 판정 |
| :--- | :---: | :---: | :---: |
| 전체 생존율 | `0.995` | `>= 0.97` | **PASS** |
| 선속도 추종 오차 (m/s) | `0.059` | `<= 0.15` | **PASS** |
| 회전 추종 오차 (rad/s) | `0.051` | `<= 0.2` | **PASS** |

> ✅ 게이트 통과 → `curriculum_phase1_best.pt` 저장, Phase 2(경사 0~25° (레벨당 2.5°))로 진행.

---
