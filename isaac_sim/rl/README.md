# PostFire Spot 보행 학습

저장소 루트에서 실행한다. 이 PC의 Isaac Lab 2.3.2와 Isaac Sim 5.1을 기준으로 한다.

```bash
# 화면에서 스폰과 접힌 팔, 갈퀴를 확인한다. 64환경, 예열 2회 + PPO 3회
./isaac_sim/rl/run_spot.sh smoke
# 본 학습은 원본 정책에서 새로 시작한다. 2048환경, 예열 100회 포함 총 3000회
./isaac_sim/rl/run_spot.sh train
# GPU 메모리가 부족하면 환경 수를 줄인다
./isaac_sim/rl/run_spot.sh train --num_envs 1024
```

### 학습 맵 선택

학습 맵은 `isaac_sim/postfire_world_refined/`만 사용한다. 기존 `isaac_sim/postfire_world/`는 문제가 있어 사용하지 않는다. 위 명령은 별도 지정 없이 refined 맵을 쓰고, 시작 시 터미널에 `[PostFire] 맵 <경로>`로 표시된다. 지형, 낙엽, 스폰, 평가가 모두 같은 폴더를 쓴다.

다른 맵을 시험할 때만 `FIRE_DIGGER_WORLD_DIR`로 폴더를 바꾼다.

```bash
FIRE_DIGGER_WORLD_DIR=/path/to/other_world ./isaac_sim/rl/run_spot.sh smoke
```

맵 폴더에는 `collision_mesh.usd`, `litter_collision.usd`, `spawn_points.json`, `terrain_height.npy`, `terrain_meta.json`, `world_gt.json`이 있어야 한다. 하나라도 없으면 `run_spot.sh`가 시작 전에 멈춘다. 같은 실험끼리 비교할 때는 학습과 평가에 같은 맵을 지정한다.

시험에서 Actor 최대 가중치 변화가 양수이고 로그 폴더에 model_4.pt가 생기는지 확인한다. 물리 검증 시 다리가 지면을 뚫거나 다른 환경의 로봇과 충돌하는지도 확인한다. 화면에서 여러 환경이 겹쳐 보이면 smoke에 --num_envs 1을 붙여 자세를 본다.

로그 위치는 ~/fire_digger_rl_logs/rsl_rl/spot_postfire/ 이다. 아래 경로는 실제 체크포인트로 바꾼다.

```bash
./isaac_sim/rl/run_spot.sh train --resume /path/to/model_999.pt --max_iterations 2000
./isaac_sim/rl/run_spot.sh play --checkpoint /path/to/model_2999.pt
```

재개 시 반복 수는 추가 횟수이며 critic 예열을 생략한다. play 명령은 체크포인트 옆 exported/policy.pt를 생성한다. 배포 전 관절 순서와 기본 자세를 확인한다.

## 평지 → 경사 → 혼합 → 실제맵 커리큘럼 (spot_vision 기반, +2~4 kg 하중)

`model_8k.pt`([felipemohr/IsaacLab-Quadruped-Tasks spot_vision](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/tree/main/models/spot_vision), 235D 관측)를 그대로 이식해 접힌 팔·갈퀴 Spot에 물탱크·호스 대비 **U(2, 4) kg 하중**(+무게중심 ±수 cm)을 더해 단계별로 학습한다. 장애물은 없다.

| Phase | 지형 | 게이트 (평가: 커리큘럼 OFF, 결정적 정책) |
| :---: | :--- | :--- |
| 1 | 평지 | 생존 ≥ 0.97, 속도 오차 ≤ 0.15 m/s, 회전 오차 ≤ 0.20 rad/s |
| 2 | 네 면 경사가 일정한 평면 피라미드 0~25° (레벨 10개, 레벨당 2.5°, 오르막·내리막) | 생존 ≥ 0.92, 상위 2레벨(≥20°) 생존 ≥ 0.85, 오차 ≤ 0.22 |
| 3 | 경사+잔요철(±3 cm) · 굴곡 언덕(진폭 ≤0.4 m) · 요철(1~6 cm) 혼합 | 생존 ≥ 0.90, 상위 2레벨 생존 ≥ 0.80, 오차 ≤ 0.25 |
| 4 | 실제 `postfire_world_refined` 지형만 (`terrain_only_collision.usd`) | 생존 ≥ 0.90, 오차 ≤ 0.25 |

```bash
./run_spot.sh curriculum                       # Phase 1부터 끝까지 자동 진행 (백그라운드 권장)
./run_spot.sh curriculum --start_phase 3       # checkpoints/curriculum_phase2_best.pt 에서 이어서
./run_spot.sh curriculum --no_viewer           # 실시간 GUI 뷰어 없이
./run_spot.sh curriculum-dashboard             # 웹 대시보드만 따로 (http://127.0.0.1:8770)
./run_spot.sh curriculum-play                  # Phase 5 정책 키보드 조종 (↑↓←→ 이동, Z/X 회전, -/= 속도, L 다시 스폰, C 카메라)
```

- 단계마다 학습 → best/last 평가 → 게이트 판정 → MP4 녹화 → 보고서 순서. **미달이면 다음 단계로 가지 않고** 같은 단계를 이어서 재학습(최대 3회), 그래도 미달이면 중단.
- 실시간 보기: 학습은 headless로 최고 속도, 별도 Isaac Sim 창이 20 iter마다 저장되는 `latest_policy.pt`를 다시 불러와 레벨별 로봇을 15초씩 돌아가며 보여준다.
- 결과: `reports/curriculum/<세션>/phaseN_aM.md`(+학습 곡선 PNG), `videos/curriculum_<세션>_phaseN_aM.mp4`, `checkpoints/curriculum_phaseN_best.pt`, 요약은 `TRAINING_REPORT.md`/`.jsonl`에 추가.
- 로그: `~/fire_digger_rl_logs/curriculum/<세션>/` (TensorBoard 이벤트, `live.json`, `pipeline_state.json`).
- PPO는 `scripts/curriculum_train.py` 안의 자체 구현을 쓴다(Isaac Sim 동봉 `tensordict 0.15.7`이 `torch 2.7`과 맞지 않아 rsl_rl import 불가). 구조·하이퍼파라미터는 rsl_rl/spot_vision과 같고, 시간 초과·맵 끝 도달은 실패가 아니라 V(s′)로 부트스트랩한다.

### 보상 정책 점검 결과 (기존 `spot_vision_env_cfg.py` 대비 수정)

| 기존 | 문제 (잘하는 로봇을 감점) | 수정 |
| :--- | :--- | :--- |
| `flat_orientation_l2` + `lin_vel_z_l2` | 경사에서 몸을 지면에 맞추면 자세 감점, 수평을 유지하면 몸통 z속도 감점 → 경사 보행은 어느 쪽이든 손해 | HeightScan 최소자승 평면의 **지면 법선 기준** 자세·법선 방향 속도 |
| `joint_torques` (τ²) | 2~4 kg 하중을 버티기만 해도 상시 감점, 오르막일수록 더 감점 | 원본 spot_vision의 `|τ·q̇|` 일률 (-1e-3) |
| `joint_deviation_l1` | 경사·보폭에 필요한 다리 자세까지 동일하게 감점 | 이동 명령 중에는 0.5배 |
| `out_of_bounds` 종료 (실패) | 멀리 잘 걸어 맵 끝에 닿은 로봇을 넘어진 것과 같이 처리 | `time_out=True` (truncation) |
| 자체 PPO의 시간 초과 처리 | 20 s 생존 종료를 낙상과 같은 종단(가치 0)으로 학습 | truncation 시 γ·V(s′) 부트스트랩 |
| best 체크포인트 = 평균 보상 최대 | 어려운 지형으로 올라간 정책일수록 보상이 낮아 '나쁜' 것으로 선택됨 | 생존×추종×지형 레벨 점수로 선택 + best/last 모두 평가 |

## 학습 중간 정책을 영상으로 보기

`--video_every`는 이어 학습한 횟수를 기준으로 체크포인트를 저장한다. 학습을 마치면 시작 정책, 지정한 간격의 중간 정책과 최종 정책을 로봇 한 대로 재생해 MP4를 만든다. 영상은 같은 시드와 19~20° 출발점에서 전진 명령 0.4 m/s로 촬영한다. 기본 8초 동안 추적하며, 먼저 종료되면 자동 리셋 직전 자세를 잠시 보여 준다.

```bash
checkpoint="$HOME/fire_digger_rl_logs/rsl_rl/spot_postfire/2026-12-12_18-00-27/model_499.pt"

./isaac_sim/rl/run_spot.sh train --resume "$checkpoint" --reward_profile rough \
  --num_envs 256 --max_iterations 30 --seed 42 --video_every 10 --skip_eval \
  --run_name rough_video_30
```

위 예에서는 추가 학습 10·20·30회에 저장한 `model_509.pt`, `model_519.pt`, `model_529.pt`와 시작 모델 `model_499.pt`를 촬영한다. `--skip_eval`은 수치 평가를 생략한다. 영상은 터미널의 `[영상 완료]` 경로인 `<실행 폴더>/videos/<촬영 시각>/`에 저장된다. `videos.json`에는 사용 모델, 초기 조건, 종료 사유와 시뮬레이션 시간이 기록된다.

이미 저장된 모델은 학습 없이 촬영할 수 있다. 실행 폴더를 넘기면 저장된 모든 체크포인트와 찾을 수 있는 시작 모델을 촬영한다. 학습 도중 중단한 실행 폴더도 지정할 수 있다.

```bash
./isaac_sim/rl/run_spot.sh video "$checkpoint" --video_seconds 6
```

### 접촉을 확인할 시험만 다시 촬영하기

아래 명령은 기존 500회 정책 한 개를 불러와 학습 없이 여섯 건을 차례로 녹화한다. `20:42`는 출발 경사 19~20° 구간의 42번째 시험이다. 평가 당시의 `--eval_seed`와 경사별 `--eval_trials`를 맞춰야 출발점, 방향, 명령이 일치한다. 병렬 평가와 한 대씩 재생할 때는 관절 초기값과 물성 난수 등이 달라져 다른 결과가 나올 수 있다.

```bash
./isaac_sim/rl/run_spot.sh video ~/fire_digger_rl_logs/rsl_rl/spot_postfire/2026-12-12_18-00-27/model_499.pt \
  --eval_seed 116 --eval_trials 100 --video_seconds 20 --contact_trials 20:42 20:30 20:29 20:6 20:37 20:17
```

- 42·30번은 출발 직후 종료, 29·6번은 정강이 접촉 후 회복 여부가 달랐던 시험이다. 37·17번은 후진 종료 위치가 각각 통나무 근처와 장애물에서 먼 곳이었다.
- 진단 영상에서만 다리 접촉 뒤 최대 1초까지 계속 촬영한다. 몸통 접촉 시 즉시 종료한다. 마지막 0.3초 내내 해당 부위 접촉이 없고 몸통 기울기가 30° 이하면 `recovered=true`다. 주행 재개 여부는 영상에서 별도로 확인한다. 관찰 시간이 부족하면 `window_truncated`로 기록한다.
- `videos/<시각>/videos.json`의 `videos[].links[]`에서 `first=true`인 부위, 최초 검출 시각·힘·기울기, 최대 힘, 최장 연속 검출 시간, `surfaces`를 확인한다. `points`에는 같은 센서 이력 구간에 보고된 PhysX 접촉 위치(m), 충돌체, 면 번호가 들어 있다. `physx_headers`가 0이면 물리 엔진의 접촉 보고 수신을 확인해야 한다.
- PostFire USD의 연결 성분을 물체별로 나눠 지면과 장애물을 구분한다. 물체 중심과 `world_gt.json`의 대응은 20cm 이내에서 유일해야 한다. 보고된 면과 접촉점 간 거리가 3cm를 넘거나 면 번호·보고가 없으면 `unknown`으로 남긴다. 이때 `nearby`는 접촉점 3cm 이내 표면 후보로만 해석한다. 두 거리는 진단용 대조 기준이다. 학습과 일반 평가의 종료 규칙은 그대로 유지한다.

## 500회 정책에서 맵 이탈 종료 처리 비교

`--map_exit timeout`(기본값)은 학습에서 맵 이탈을 시간 제한 종료로 처리한다. `--map_exit failure`는 실패 종료로 처리한다. 두 실행 모두 몸통의 x 또는 y 절댓값이 9.4 m를 넘으면 에피소드가 끝난다. 아래 명령은 같은 체크포인트에서 각각 200회 추가 학습한다. 다른 실행을 비교할 때는 `checkpoint`를 해당 500회 모델 경로로 바꾼다.

```bash
checkpoint="$HOME/fire_digger_rl_logs/rsl_rl/spot_postfire/2026-12-12_18-00-27/model_499.pt"

./isaac_sim/rl/run_spot.sh train --resume "$checkpoint" --max_iterations 200 --num_envs 1024 --seed 42 --eval_seed 116 --map_exit timeout --run_name map_exit_timeout_200
./isaac_sim/rl/run_spot.sh train --resume "$checkpoint" --max_iterations 200 --num_envs 1024 --seed 42 --eval_seed 116 --map_exit failure --run_name map_exit_failure_200
```

각 실행의 터미널과 `params/env.yaml`의 `terminations.terrain_out_of_bounds.time_out`에서 적용값을 확인한다. 양쪽에서 최종 `model_699.pt`를 저장한다. 같은 평가 시드로 측정한 500회·700회 차이를 `command_summary.csv`의 후진 이탈률과 `summary.csv`의 20초 생존율, 주행 성공률, 수평·회전 추종 오차로 비교한다. 후진 이탈 건수는 `trials.csv`에서 `command=backward`와 `reason=terrain_out_of_bounds`인 행을 센다.

## 추종 보상 묶음으로 이어 학습

`--reward_profile tracking`은 수평·회전 추종 오차에 더 민감하게 만들고, 발의 접촉 타이밍을 맞추는 `gait` 보상의 비중을 줄인다. 아래 값은 1차 비교용이다.

| 항목 | 기본 `spot` | `tracking` |
| --- | ---: | ---: |
| 수평 추종 오차 척도 `std` | 1.0 m/s | 0.6 m/s |
| 회전 추종 오차 척도 `std` | 2.0 rad/s | 1.0 rad/s |
| 보행 패턴 `gait` 가중치 | 10.0 | 5.0 |

맵 이탈 실험 A를 대조군으로 사용한다. 같은 500회 체크포인트에서 200회를 추가하고 같은 고정 명령으로 평가한다.

```bash
checkpoint="$HOME/fire_digger_rl_logs/rsl_rl/spot_postfire/2026-12-12_18-00-27/model_499.pt"

./isaac_sim/rl/run_spot.sh train --resume "$checkpoint" --max_iterations 200 \
  --num_envs 1024 --seed 42 --eval_seed 116 --map_exit timeout \
  --reward_profile tracking --run_name reward_tracking_200
```

터미널과 `params/env.yaml`의 `rewards`에서 적용값을 확인한다. `--yaw_tracking_std`를 함께 지정하면 선택한 프로필의 회전 오차 척도를 덮어쓴다. 프로필을 비교할 때는 고정 명령 평가의 수평·회전 오차, 후진 이탈, 20초 생존율과 주행 성공률을 사용한다. 학습 중 평균 보상은 실행 안에서 추세를 확인하는 데 쓴다.

## Spot 기존 보상과 험지 보상 비교

`spot`과 `rough`를 같은 500회 체크포인트에서 각각 200회 이어 학습한다. 표의 수치는 첫 비교용이다. 양쪽 모두 48차원 관측, 속도 추종 보상, 커리큘럼과 몸통·다리 1 N 종료 조건을 사용한다.

| 항목 | `rough`에서 적용하는 내용 |
| --- | --- |
| 발 높이 | 지형 높이표 기준 10 cm 목표를 넘는 쪽의 제곱 오차에 0.25를 곱한다. |
| 보행 타이밍 | 저속·회전·경사·장애물 인근에서 대각선 동기화와 발별 시간 편차 항목을 기존의 35~100%로 적용한다. 이동 중 발 디딤 점수는 0.3초에서 부드럽게 정점에 도달한 뒤 감소하며, 명령 방향 이동이 있어야 점수를 받는다. |
| 몸통 자세 | 주변 지형 표본으로 추정한 지지면에 대해 15°, 수직 자세에 대해 6°의 허용 범위를 둔다. 두 범위를 모두 벗어나면 기울기 초과분을 벌점으로 적용하고, 기존 롤·피치 각속도 벌점도 사용한다. |

저장소 루트에서 실행한다.

```bash
checkpoint="$HOME/fire_digger_rl_logs/rsl_rl/spot_postfire/2026-12-12_18-00-27/model_499.pt"

for profile in spot rough; do
  ./isaac_sim/rl/run_spot.sh train --resume "$checkpoint" --max_iterations 200 \
    --num_envs 1024 --seed 42 --map_exit timeout --reward_profile "$profile" \
    --eval_trials 100 --eval_seed 116 --eval_rough_diagnostics --run_name "rough_ab_${profile}_200" || break
done
```

두 실행의 `model_699.pt`를 `report.html`의 고정 명령 성공률과 장애물 횡단 결과로 비교하고, 각 보고서에 함께 평가한 `model_499.pt`도 확인한다. 추가 평가는 다음 CSV에 기록한다.

- `obstacle_trials.csv`는 PostFire의 동일한 장애물과 접근점으로부터 돌·통나무 중심부를 거쳐 반대편까지 진행했는지 기록한다. 판정은 `world_gt.json`의 수평 좌표와 몸통 궤적을 사용한다.
- `turn_trials.csv`는 `vx=vy=0`, `wz=±0.4 rad/s`로 회전시키고, 축별 오차가 동시에 `vx·vy ≤ 0.10 m/s`, `wz ≤ 0.20 rad/s`인 시간의 비율을 기록한다. 관찰 시간과 전체 20초 기준을 함께 제공한다.
- `contact_diagnostics.csv`는 고정 명령을 다시 적용하고 첫 다리 접촉 뒤 최대 1초간의 링크별 최대 힘과 20 ms 표본 기준 누적·최장 연속 접촉 시간을 기록한다. 몸통 접촉·추락·맵 이탈은 즉시 종료한다. 마지막 0.3초간 몸통·다리 접촉 표본이 없고 기울기 30° 이하이면 진단상 회복으로 표시한다. 시간이 부족한 경우와 몸통 접촉은 별도로 표시한다.

이 프로필은 지형 높이표로 발 높이를 계산한다. 돌·통나무의 위치는 타이밍 보상과 횡단 평가에 쓰고, 충돌 표면의 레이캐스트 높이는 아직 확인 안 함이다.

## Isaac Lab · MuJoCo 통합 모니터

저장소 루트에서 실행하고 [로컬 모니터](http://127.0.0.1:8765)를 연다. 서버는 실행한 PC의 루프백 주소에만 연결된다. 학습과 모니터는 별도 터미널에서 실행한다.

### 맥에서 시작하기

Python 3.10 이상을 사용한다. MuJoCo 학습용 가상환경이 있으면 해당 환경을 활성화한다. 모니터만 볼 때는 다음처럼 전용 환경을 만들어도 된다. 설치는 환경마다 한 번이면 된다.

```bash
python3 -m venv ~/venvs/spot_monitor
source ~/venvs/spot_monitor/bin/activate
python -m pip install -r isaac_sim/rl/requirements-monitor.txt
python isaac_sim/rl/spot_monitor.py --source mujoco
```

- **학습 현황**에서 실행을 선택한다. MuJoCo도 3초마다 상태와 TensorBoard 기록을 읽는다. 카드·추세 판단·보상 분해·단계 경계는 선택한 실행 기준이다. 비교 대상을 고르면 상대 실행이 주황색 파선으로 겹쳐 표시된다. 가로축은 누적 반복이고, 커서를 놓으면 그 반복에 실제로 기록된 값을 보여 준다.
- **평가 결과**에서 경사 구간과 정책을 고른다. Isaac 평가 한 건에 원본과 여러 체크포인트가 들어 있으면 같은 평가를 비교 대상으로 선택하고 다른 정책을 지정할 수 있다. MuJoCo는 기존 `summary.csv`와 `command_summary.csv`를 그대로 읽는다. 출력 전에는 평가 표가 나타나지 않는다. 원본 기준은 `eval_original_s116_rigid`다.
- **비교 대상**에서 다른 시뮬레이터 또는 같은 시뮬레이터의 실행을 고른다. 표에서 위쪽 청록색은 선택한 실행, 아래쪽 주황색은 비교 실행이다. 경사·명령이 한쪽에만 있으면 다른 쪽은 빈 값으로 표시한다. 시드·명령 배율·경사·시행 수·물성 등 조건을 확인한다. 시뮬레이터 사이에는 방향·상대 크기·증감 추세를 비교한다.

| 입력 | 기본 경로 | 경로 변경 |
|---|---|---|
| Isaac 학습 | `~/fire_digger_rl_logs/rsl_rl/spot_postfire/<실행>/` | `--log-root`로 `rsl_rl`의 상위 폴더 지정 |
| Isaac 평가 | 위 실행 아래 `evaluation/<시각>/` | 동일 |
| MuJoCo 학습·평가 | `isaac_sim/mujoco/results/<실행>/` | `--mujoco-root`로 실행들을 담은 폴더 지정 |

맥에서 PC A 기록도 비교하려면 해당 PC의 로그를 복사하거나 공유 디스크로 연결한다. 예를 들어 `/Volumes/Spot/logs/rsl_rl/spot_postfire/` 구조이면 아래처럼 연다. 서버가 다른 PC에서 자동으로 파일을 가져오지 않는다. 학습 기록은 이벤트·상태 파일, 평가 기록은 CSV와 `models.json` 또는 `meta.json`이 필요하다. MuJoCo 짝 검정에는 `conditions.json`도 복사한다. 정책 가중치 없이도 조회할 수 있다.

```bash
python isaac_sim/rl/spot_monitor.py --source mujoco --log-root /Volumes/Spot/logs \
  --mujoco-root "$PWD/isaac_sim/mujoco/results" --port 8765
```

### 정책 비교와 신뢰구간

1. **평가 결과**에서 개선 여부를 볼 실행과 정책을 선택한다. **비교 대상**에 기준 실행을 고른다. 예를 들어 Isaac에서 같은 평가 폴더를 두 번 고르고 선택 정책을 3000회, 비교 정책을 원본 0회로 둔다.
2. **정책 비교**의 차이는 선택 값에서 비교 값을 뺀 값이다. 주행 성공은 20초 생존, 선속도 오차 ≤ 0.25 m/s, 회전 오차 ≤ 0.30 rad/s를 모두 만족한 경우다. 성공률이 10%에서 15%로 오르면 차이는 +5%p다. 퇴행 비율의 분모는 기준 정책의 성공 수이며 신규 성공 비율의 분모는 기준 정책의 실패 수다.
3. **군집 p와 Holm p**를 먼저 본다. 같은 출발점을 반복한 시험은 그 지점의 시행 전체를 한꺼번에 교환한다. 차이의 95% 구간은 경사별 시행 가중치를 고정하고 출발점을 복원 추출한 백분위 부트스트랩 3,000회 결과다. 경사별 유효 지점이 2개 미만이면 군집 추론을 생략한다. 지점이 적거나 전환이 없으면 구간이 좁아질 수 있다. 이는 주어진 맵·시드에서의 비교이며 학습 시드와 새 지형에 대한 불확실성은 포함하지 않는다.
4. **시행별 검정**에는 이항 지표의 양측 McNemar 정확 검정, 연속 지표의 양측 평균차 순열 검정과 Wilcoxon 부호순위 검정이 있다. Wilcoxon은 0을 제외하고 동률에는 평균 순위를 준다. 부호 교환은 0이 아닌 단위가 15개 이하면 전수, 그 외에는 9,999회 난수 추출이다. 재표집 시드는 116이다. Holm 보정은 한 정책 쌍의 각 검정 열 안에서 적용한다. 여러 체크포인트를 탐색하면서 얻은 가장 작은 p값에 대한 보정은 별도로 필요하다. 비율의 Wilson 95% 구간과 시행별 검정은 시행 독립을 가정해 반복 출발점에서는 참고용이다.

`trials.csv`의 경사·시행 번호가 일대일로 대응하고 출발점, 좌표, yaw, 명령과 기록된 물성이 일치해야 한다. 같은 시뮬레이터와 평가 시드를 요구하며 MuJoCo는 장면과 초기 관절 상태도 대조한다. 비교가 불가능하면 사유를 보여 준다. Isaac과 MuJoCo 사이에서는 명령별 편향 부호와 경향을 본다. 통계는 경사 선택과 관계없이 전체 시행 기준이다. 유효한 짝만 지표별로 사용한다. 초기 종료의 영향을 확인하려면 두 정책 모두 완주한 짝의 추종 오차도 함께 본다.

**상세 분석**에서 시행 분포, 물성별 성능, 접촉 후 회복, 정지·외란 응답, 장애물 횡단, 제자리 회전, 동일 시나리오 체크포인트 순위를 확인한다. P95는 시행별 값의 95백분위수다. CVaR 10%는 최악의 시행 수를 올림해 평균한다. 정지·외란은 `response_trials.csv`, 장애물은 `obstacle_trials.csv`, 회전은 `turn_trials.csv`를 읽는다. 회복은 MuJoCo `reward_diagnostics.csv`의 추가 스텝 또는 Isaac `contact_diagnostics.csv`의 관찰 시간이 양수인 시행을 분모로 쓴다. 링크별 중복은 한 번만 세고 관찰 도중 종료된 사례도 포함한다.

선택 입력이 없으면 해당 값은 미기록으로 남긴다.

- `trials.csv`에 시행별 이동 비용 `cot`, 지지 다각형 경계까지의 부호 있는 안정 여유 `stability_margin_m`, 보행 주기 변동계수 `gait_cv`, 평가 세트 `split`을 추가할 수 있다.
- 평가 폴더의 `learning_curve.csv`에는 동일 실험과 평가 프로토콜에 속하는 `training_seed,step,env_steps,split,success_pct`를 기록한다. 학습 시드·정책 반복·세트마다 한 행이다. `env_steps`는 누적 환경 스텝, 성공률은 0~100이다. `seen`과 `unseen` 차이는 일반화 격차, `flat`의 원본 0회와 현재 차이는 평지 망각이다. 같은 시드끼리 차이를 구하고 평균한다. 한 세트에서 시드가 2개 이상이면 표본 표준편차도 표시한다. `test`에서 성공률 80%에 도달한 첫 관측 환경 스텝을 학습 효율의 예시 기준으로 쓴다.

### MuJoCo 3단계 학습 루프에 기록 연결

학습 환경에도 `requirements-monitor.txt`를 설치한다. [TrainingLog](../mujoco/training_log.py)는 주 프로세스에서 한 번 열고 각 PPO 반복의 집계값을 전달한다. 아래는 학습 루프 연동 예시다. `train_iteration`은 학습기에서 제공하는 함수로 대체한다. 모니터 자체는 PPO 학습을 시작하지 않는다.

```python
from isaac_sim.mujoco.training_log import TrainingLog  # 저장소 루트에서 모듈 실행

with TrainingLog(run_name, iterations=iterations, num_envs=num_envs, seed=seed,
                 start=start, resume=checkpoint, warmup=warmup) as log:
    for step in range(start, start + iterations):
        stats = train_iteration(step)
        log.write(step, fps=stats.fps, reward=stats.mean_return, length=stats.mean_steps,
                  stage=stats.stage, slope=stats.max_slope_deg,
                  error_xy=stats.error_xy, error_yaw=stats.error_yaw,
                  rewards=stats.terms, terminations=stats.termination_rates,
                  extra={"Policy/mean_noise_std": stats.noise_std,
                         "Loss/value_function": stats.value_loss})
    log.actor_delta = float(stats.actor_delta)  # 시작 대비 최대 Actor 가중치 변화량을 측정했을 때만
```

- `isaac_sim/mujoco/` 안에서 스크립트를 직접 실행하면 `from training_log import TrainingLog`를 쓴다. 실행 이름은 새 폴더명이다. 기본 경로 변경 시 `root=`와 모니터의 `--mujoco-root`를 맞춘다. 가중치 저장은 학습기가 담당하며 `log.directory / f"model_{step}.pt"` 형식으로 저장하면 목록에 표시된다.
- `start`는 0부터 세는 누적 인덱스, `iterations`는 이번에 실행할 반복 수다. 처음에는 `start=0, resume=None`이다. 재개할 때는 새 이름과 시작 인덱스, 이전 파일 경로를 전달한다. 정상 완료, 조기 중단, 예외 상태가 각각 기록된다.
- `fps`는 초당 전체 환경의 스텝 수다. `reward`는 평균 에피소드 보상 합계, `length`는 평균 정책 스텝 수다. `rewards`는 완료된 에피소드의 `Rewards.common`을 항목별로 평균하고 최대 에피소드 길이 20초로 나눈 사전이다. 유예 구간은 제외한다. `terminations`는 `time_out`, `body_contact`, `terrain_out_of_bounds`, `fell_through`별 비율(0~1)이다. 표본이 없을 때는 해당 인자를 생략한다.
- `stage`는 0부터 시작하며 `slope` 단위는 도다. `extra`에는 추가 TensorBoard 태그를 전달할 수 있다. 이미 동일한 태그로 이벤트를 쓰는 학습기라면 기록기를 중복 연결하지 않는다.

**PPO 학습 진단**은 기존 TensorBoard 스칼라를 읽는다. MuJoCo 학습기는 위 `log.write`의 `extra` 대신 다음 사전을 `ppo=ppo`로 넘길 수 있다. 측정하지 않은 키는 생략한다. 아래 배열은 행동 차원 합산 후 표본당 한 값이며 텐서는 미리 `.detach().cpu().numpy()`로 변환한다.

```python
from isaac_sim.mujoco.training_log import batch_metrics

ppo = batch_metrics(old_log_prob, new_log_prob, returns, values, clip_range)
ppo.update(value_loss=value_loss, policy_loss=policy_loss, entropy=entropy,
           learning_rate=learning_rate, noise_std=noise_std, target_kl=desired_kl,
           grad_norm=grad_norm_before_clip)
```

확률비를 r이라 하면 Approx KL은 r − 1 − log(r)의 평균, Clip 비율은 |r − 1|이 clip_range를 넘는 표본의 비율이다. 설명 분산은 1 − Var(반환 − 예측) / Var(반환)이며 반환이 상수면 생략한다. 목표 KL은 `Policy/target_kl` 또는 `params/agent.yaml`의 `algorithm.desired_kl`을 쓴다. 목표가 없으면 KL 판정을 보류한다. `spot_ppo_metrics.py`의 주의 기준은 초기 진단용이다. PASS가 주행 성공을 보장하지 않는다. 과거에 저장하지 않은 손실·확률비·기울기는 로그에서 복원할 수 없다.

### GPU PC A에서 시작하기

기존 명령을 그대로 사용한다. `run_spot.sh monitor`는 Isaac Python을 우선 사용하고, 없으면 활성 Python 환경 또는 `~/venvs/fd_mujoco`를 사용한다. `SPOT_MONITOR_PYTHON`으로 실행 파일을 직접 지정할 수도 있다.

```bash
./isaac_sim/rl/run_spot.sh monitor
```

- 3초마다 로그를 확인한다. 초기화, Critic 예열, PPO 학습, 자동 평가, 완료 및 중단 상태를 표시한다. 보상, 에피소드 길이, 추종 오차 지표, 맵 이탈 종료 지표와 스폰 경사 상한의 추이를 볼 수 있다.
- 그래프 위의 **학습이 좋은 방향으로 가고 있나요?**에서 같은 커리큘럼의 직전 30회와 최근 30회 평균을 비교한다. 맵 이탈, 수평 속도 오차, 회전 속도 오차로 방향을 판단한다. 에피소드 길이와 보상은 해석에 함께 표시한다. 예열 또는 커리큘럼 전환 직후에는 같은 조건의 연속 60회 기록을 기다린다.
- 변화 기준은 직전 평균의 5%와 항목별 최소 폭 중 큰 값이다. 최소 폭은 맵 이탈 3%p, 추종 오차 지표 각 0.02, 에피소드 길이 25스텝, 보상 2점이다. 이 판정은 학습 중 추세를 보기 위한 것이며 주행 성공률과 명령별 오차는 자동 평가 보고서에서 확인한다.
- TensorBoard를 열지 않아도 되도록 모든 학습 기록을 한국어 이름으로 보여 준다. 영어 태그는 이름에 마우스를 올리면 보인다. 모든 그래프의 점선은 커리큘럼 단계가 바뀐 반복이다.
  - **점수를 어디서 얻고 어디서 잃나요?**: `Episode_Reward/*` 항목의 최근 50회 평균을 얻는 점수와 잃는 점수(패널티) 막대로 나눈다. 지금 커리큘럼 단계의 처음 50회와 비교해 늘었는지 줄었는지 표시한다.
  - **에피소드가 왜 끝나나요?**: `Episode_Termination/*` 종료 원인별 그래프다.
  - **보상 항목별 추이** (접힘): 보상 항목마다 그래프를 하나씩 보여 준다.
  - **학습이 건강한가요?** (접힘): 비유한 값, 지형 추락, 탐색 표준편차 0.05 미만, Critic 손실 10배 급증, 예열 중 Actor 고정, 학습 뒤 Actor 변화량을 정상·주의·문제·미판정으로 판정한다. `Loss/*`·`Policy/*` 그래프를 함께 보여 준다. 문제가 있으면 섹션이 자동으로 펼쳐지고 진행률 카드에도 경고가 뜬다. 기준값은 `spot_monitor.py`의 `NOISE_FLOOR`·`VALUE_LOSS_SPIKE` 상수다.
- 이어 학습할 때 진행률은 추가로 요청한 반복 횟수를 기준으로 계산한다. 그래프와 체크포인트는 누적 반복으로 표시한다. 예상 시간은 최근 반복 속도로 계산한 학습 종료까지의 추정치이며 자동 평가 시간은 별도로 걸린다.
- 왼쪽 목록에서 과거 실행을 선택한다. 이전 버전의 로그는 보존된 이벤트와 완료 파일로 상태를 표시한다. 평가 보고서가 생성되면 해당 실행 화면에서 열 수 있다.
- 포트를 바꾸려면 `monitor --port 8766`을 사용한다. 학습에서 `--log_root /path/to/logs`를 지정했다면 `monitor --log-root /path/to/logs`처럼 같은 상위 폴더를 지정한다. 모니터 터미널의 `Ctrl+C`로 화면 서버를 종료한다.

## 자동 평가와 결과 확인

`train`이 정상 종료되면 같은 프로세스에서 학습 씬을 닫고 평가용 Play 씬을 연다. 원본 NVIDIA 정책과 500·1,000·2,000·3,000회 및 마지막 업데이트 정책 중 실제 저장된 대상을 비교한다. 반복 번호는 0부터 시작하므로 500회 모델은 `model_499.pt`다. 이어 학습한 경우 원래 폴더가 남아 있으면 재개 이전의 비교 모델도 찾는다. 이전 버전에서 정확한 비교 시점 파일이 없으면 해당 시점을 건너뛴다.

- 평가가 끝나면 터미널의 `[평가 완료]` 옆 파일 주소를 브라우저에서 연다. 별도 서버가 필요 없다.
- 실행 폴더의 `evaluation/<평가시각>/` 아래에 `report.html`, `summary.csv`, `trials.csv`, `models.json`과 TensorBoard 이벤트가 생긴다. `command_summary.csv`는 정책·경사·명령별 요약이다. `response_summary.csv`와 `response_trials.csv`는 정지·외란 응답을, `backward_traces.csv`는 약 10 Hz의 후진 궤적과 속도 시계열을 담는다. 재평가마다 새 폴더를 만든다.
- TensorBoard는 별도 터미널에서 아래 명령으로 켜고 http://localhost:6006 에서 확인한다. 학습 중에는 `Train`과 `Episode_Termination`을, 종료 후에는 `Evaluation`, `Evaluation_Command`, `Evaluation_Response`를 확인한다. 평가 그래프에서 0은 NVIDIA 원본이다.
- 기존에 시작한 프로세스에는 자동 평가가 적용되지 않는다. 아래 evaluate 명령으로 실행 폴더를 지정한다. 현재 설정의 Play 씬에서 재평가하므로 과거 학습 당시 환경과 다를 수 있다.

```bash
./isaac_sim/rl/run_spot.sh tensorboard
./isaac_sim/rl/run_spot.sh evaluate /path/to/run_directory
```

### 평가 방법

- 본 학습은 경사 구간당 100회, smoke는 구간당 5회다. 두 구간을 동시에 실행하므로 평가 환경 수는 `--eval_trials`의 두 배다. 예를 들어 `train --eval_trials 50`은 100개 환경을 사용한다. `--eval_seed` 기본값은 116이며 `--skip_eval`로 학습만 할 수 있다.
- 출발점 반경 0.5 m의 최대 경사가 14~15° 또는 19~20°인 후보를 재사용한다. 같은 맵에서 정책마다 출발 자세, 속도 명령, 환경별 물리 조건과 초기화 시드를 맞춘다. 전진, 후진, 좌우 회전 주행, 대각선 주행을 시험한다. 일정 경사의 등판 시험이나 미학습 지형의 일반화 시험은 별도로 필요하다.
- 각 환경의 첫 에피소드만 측정한다. 20초 생존하며 평균 수평 속도 오차가 0.25 m/s 이하이고 평균 회전 오차가 0.30 rad/s 이하이면 주행 성공이다. 몸통·다리 접촉은 종료 신호이며 실제 전복과 일치하지 않을 수 있다. 맵 이탈은 별도 종료로 집계한다.
- 속도 오차는 로봇 기준 명령과 실측의 차이로 계산한다. 기울기는 중력 기준 몸통 각도, 미끄럼은 접촉력 1 N 초과 시 발의 수평 속도다. 보고서의 합격 기준은 검토용 제안값이다.
- 고정 명령 시험에서 `vx`, `vy`, `wz`별 평균 절대 오차와 편차(실측 − 명령)를 계산한다. 같은 초기 자세에서 명령을 적분한 기준 경로에 대한 최대 횡오차와 최대 방향 오차, 기울기와 발 미끄럼의 시행별 P95를 기록한다. HTML의 후진 그래프는 경사별로 마지막 정책의 맵 이탈 사례를 우선해 최대 횡오차가 큰 시행을 선택하고 같은 시행의 모든 정책을 겹쳐 그린다.
- 별도 평가 묶음은 같은 출발 위치를 사용하고 전진 후 정지, 후진 후 정지, 전진 중 측면 외란을 번갈아 배정한다. 5초에 속도를 0으로 명령하거나 몸통 왼쪽으로 수평 속도를 0.35 m/s 더한다. 수평·회전 속도 오차가 각각 0.10 m/s, 0.20 rad/s 이내로 0.5초 연속 유지되고 20초를 생존하면 응답 성공이다. 응답 시간, 정지 후 최대 변위, 정지 시험을 완주한 경우 마지막 5초의 최대 밀림을 함께 보고한다. 정책마다 기존 고정 명령 평가와 응답 평가를 순서대로 실행한다.

앱 없이 집계와 파일 출력을 검사하려면 저장소 루트에서 `~/isaacsim/python.sh isaac_sim/rl/test_spot_evaluation.py`를 실행한다.

## 모델과 보상

- prepare_spot.py가 NVIDIA 5.1 spot.usd에 spot_with_arm.usd의 접힌 팔 형상을 고정하고 관성, 질량, 무게중심을 합산한다. 팔은 주행 중 고정되며 굴착 제어는 포함하지 않는다. 팔 자체는 시각 형상이다. 갈퀴는 지지대와 가로대, 이빨 4개의 외형에 각각 충돌 판정을 적용한다. 기존 갈퀴 질량 0.6 kg, 질량 중심과 관성은 유지한다.
- STOW 각도와 갈퀴 치수, 질량 0.6 kg은 설계 가정이다. 합산 몸통 24.775 kg에 ±2.5 kg, 무게중심 x/z ±2 cm, y ±1 cm 편차를 적용한다.
- 관측 48개, 다리 제어 12축, 50 Hz. 발 높이 보상은 terrain_height.npy 지면 기준이며 돌과 통나무 표면은 별도로 추적하지 않는다.
- 스폰 경사 상한은 0회부터 15°, 300회부터 18°, 800회부터 20°다. 속도 범위는 저속, 주행 노드 설정, 해당 설정의 1.2배 순으로 넓힌다.
- 로컬 .assets/는 Git 제외 대상이다. 다른 PC에서는 최초 모델과 정책 다운로드에 네트워크가 필요하며 학습 맵 postfire_world_refined/는 저장소에 포함되어 있다.
