# Phase 1 — 평지 | 시도 1 → **PASS**

- 세션: `20261215_110358` · 작성: 2026-12-15 11:09:32
- 초기 가중치: `/home/rokey/Fire_Digger/isaac_sim/rl/.assets/spot_vision/model_8k.pt`
- 학습: 150 iter · 3.5 분 · 종료 사유 `early_stop@150 (게이트 충족 + 레벨 정체 40회 연속)` · 병렬 환경 4096
- 평가 체크포인트: `/home/rokey/fire_digger_rl_logs/curriculum/20261215_110358/phase1_a1/best.pt` (best) → 복사본 `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/curriculum_phase1_a1.pt`
- 로봇: Spot + 접힌 팔·갈퀴 (몸통 링크 24.775 kg) + 랜덤 하중 2.001~3.999 kg (평균 3.005 kg), 전체 평균 42.672 kg
- 영상: `/home/rokey/Fire_Digger/isaac_sim/rl/videos/curriculum_20261215_110358_phase1_a1.mp4`

## 게이트 판정 (커리큘럼 OFF · 결정적 정책 · 모든 레벨 균등 배치 · 20 s 에피소드)

| 지표 | 측정값 | 기준 | 판정 |
| :--- | :---: | :---: | :---: |
| 전체 생존율 | `0.995` | `>= 0.97` | ✅ PASS |
| 선속도 추종 오차 (m/s) | `0.059` | `<= 0.15` | ✅ PASS |
| 회전 추종 오차 (rad/s) | `0.051` | `<= 0.2` | ✅ PASS |

- 평가 로봇 1024대 · 평균 속도 0.379 m/s · 평균 이동거리 3.00 m · 경험한 최대 지면 경사(평균) 0.0°
- 실패 원인: 몸통 접촉 4 · 허벅지 충돌 0 · 전복 1
- 하중별 생존율: 2~3 kg `0.996` / 3~4 kg `0.994` · 추종 오차 0.059 / 0.060 m/s

## 지형 유형별 결과

| 유형 | 로봇 수 | 생존율 | 추종 오차 |
| :--- | :---: | :---: | :---: |
| flat | 1024 | 0.995 | 0.059 |

참고: 다른 후보 `last` 생존율 0.995 · 추종 오차 0.059

## 학습 곡선

![curves](phase1_a1_curves.png)

## 결정

✅ 게이트 통과 → `curriculum_phase1_best.pt` 저장, Phase 2(경사 0~25° (레벨당 2.5°))로 진행.
