# Phase 4 — 평활화 산지 맵 (지형만) | 시도 1 → **PASS**

- 세션: `20261215_110358` · 작성: 2026-12-15 14:07:09
- 초기 가중치: `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/curriculum_phase3_best.pt`
- 학습: 200 iter · 8.2 분 · 종료 사유 `early_stop@200 (게이트 충족 + 레벨 정체 40회 연속)` · 병렬 환경 4096
- 평가 체크포인트: `/home/rokey/fire_digger_rl_logs/curriculum/20261215_110358/phase4_a1/last.pt` (last) → 복사본 `/home/rokey/Fire_Digger/isaac_sim/rl/checkpoints/curriculum_phase4_a1.pt`
- 로봇: Spot + 접힌 팔·갈퀴 (몸통 링크 24.775 kg) + 랜덤 하중 2.001~3.999 kg (평균 3.005 kg), 전체 평균 42.672 kg
- 영상: `/home/rokey/Fire_Digger/isaac_sim/rl/videos/curriculum_20261215_110358_phase4_a1.mp4`

## 게이트 판정 (커리큘럼 OFF · 결정적 정책 · 모든 레벨 균등 배치 · 20 s 에피소드)

| 지표 | 측정값 | 기준 | 판정 |
| :--- | :---: | :---: | :---: |
| 전체 생존율 | `0.990` | `>= 0.9` | ✅ PASS |
| 선속도 추종 오차 (m/s) | `0.078` | `<= 0.25` | ✅ PASS |

- 평가 로봇 512대 · 평균 속도 0.366 m/s · 평균 이동거리 2.36 m · 경험한 최대 지면 경사(평균) 17.2°
- 실패 원인: 몸통 접촉 5 · 허벅지 충돌 0 · 전복 0
- 하중별 생존율: 2~3 kg `0.992` / 3~4 kg `0.988` · 추종 오차 0.076 / 0.080 m/s

참고: 다른 후보 `best` 생존율 0.998 · 추종 오차 0.082

## 학습 곡선

![curves](phase4_a1_curves.png)

## 결정

✅ 게이트 통과 → `curriculum_phase4_best.pt` 저장, Phase 5(평활화 산지 맵 (돌·통나무·그루터기·낙엽 포함))로 진행.
