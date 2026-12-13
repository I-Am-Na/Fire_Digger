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

시험에서 Actor 최대 가중치 변화가 양수이고 로그 폴더에 model_4.pt가 생기는지 확인한다. 물리 검증 시 다리가 지면을 뚫거나 다른 환경의 로봇과 충돌하는지도 확인한다. 화면에서 여러 환경이 겹쳐 보이면 smoke에 --num_envs 1을 붙여 자세를 본다.

로그 위치는 ~/fire_digger_rl_logs/rsl_rl/spot_postfire/ 이다. 아래 경로는 실제 체크포인트로 바꾼다.

```bash
./isaac_sim/rl/run_spot.sh train --resume /path/to/model_999.pt --max_iterations 2000
./isaac_sim/rl/run_spot.sh play --checkpoint /path/to/model_2999.pt
```

재개 시 반복 수는 추가 횟수이며 critic 예열을 생략한다. play 명령은 체크포인트 옆 exported/policy.pt를 생성한다. 배포 전 관절 순서와 기본 자세를 확인한다.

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

## 실시간 학습 모니터

GPU PC A에서 저장소 루트를 기준으로 아래 명령을 실행하고 같은 PC의 브라우저에서 [Spot 강화학습 모니터](http://127.0.0.1:8765)를 연다. 학습은 별도 터미널의 `run_spot.sh train`으로 실행한다. 모니터는 기존 Isaac Python과 TensorBoard를 사용한다.

```bash
./isaac_sim/rl/run_spot.sh monitor
```

- 3초마다 로그를 확인한다. 초기화, Critic 예열, PPO 학습, 자동 평가, 완료 및 중단 상태를 표시한다. 보상, 에피소드 길이, 추종 오차 지표, 맵 이탈 종료 지표와 스폰 경사 상한의 추이를 볼 수 있다.
- 그래프 위의 **학습이 좋은 방향으로 가고 있나요?**에서 같은 커리큘럼의 직전 30회와 최근 30회 평균을 비교한다. 맵 이탈, 수평 속도 오차, 회전 속도 오차로 방향을 판단한다. 에피소드 길이와 보상은 해석에 함께 표시한다. 예열 또는 커리큘럼 전환 직후에는 같은 조건의 연속 60회 기록을 기다린다.
- 변화 기준은 직전 평균의 5%와 항목별 최소 폭 중 큰 값이다. 최소 폭은 맵 이탈 3%p, 추종 오차 지표 각 0.02, 에피소드 길이 25스텝, 보상 2점이다. 이 판정은 학습 중 추세를 보기 위한 것이며 주행 성공률과 명령별 오차는 자동 평가 보고서에서 확인한다.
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

- prepare_spot.py가 NVIDIA 5.1 spot.usd에 spot_with_arm.usd의 접힌 팔 형상을 고정하고 관성, 질량, 무게중심을 합산한다. 팔은 주행 중 고정되며 굴착 제어는 포함하지 않는다. 팔 자체는 시각 형상이고 갈퀴에는 단일 박스 충돌체가 있다.
- STOW 각도와 갈퀴 치수, 질량 0.6 kg은 설계 가정이다. 합산 몸통 24.775 kg에 ±2.5 kg, 무게중심 x/z ±2 cm, y ±1 cm 편차를 적용한다.
- 관측 48개, 다리 제어 12축, 50 Hz. 발 높이 보상은 terrain_height.npy 지면 기준이며 돌과 통나무 표면은 별도로 추적하지 않는다.
- 스폰 경사 상한은 0회부터 15°, 300회부터 18°, 800회부터 20°다. 속도 범위는 저속, 주행 노드 설정, 해당 설정의 1.2배 순으로 넓힌다.
- 로컬 .assets/는 Git 제외 대상이다. 다른 PC에서는 최초 모델과 정책 다운로드에 네트워크가 필요하며 postfire_world/는 별도로 준비한다.
