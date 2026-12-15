# Spot Vision 150회 바닥 비교

저장소 루트의 터미널에서 실행한다. 학습 없이 기존 모델을 읽고, 두 맵을 서로 다른 Isaac Lab 프로세스에서 순서대로 평가한다. GUI에서 USD를 미리 열 필요는 없다.

```bash
bash isaac_sim/rl/run_vision_floor.sh check
bash isaac_sim/rl/run_vision_floor.sh run
```

첫 명령은 앱을 시작하지 않는다. 두 번째는 시뮬레이터와 카메라를 headless로 실행한다. 중단하면 이미 저장한 배치가 남고 새 실행은 새 폴더를 만든다. 모든 배치가 저장된 경우에만 아래 명령으로 보고서를 다시 만들 수 있다.

```bash
bash isaac_sim/rl/run_vision_floor.sh report "$RESULT_DIR"
```

`RESULT_DIR`은 시작할 때 표시되는 평가 폴더의 절대 경로다. 기본 위치는 `~/Documents/Fire_Digger_공유/Spot_Vision_바닥비교/<시각>_<고유값>/`이다. 완료 후 해당 폴더의 `index.html`을 Chrome으로 연다. 로컬 영상 링크를 유지하려면 폴더 전체를 보관한다.

- `plan.json`에 입력 파일 해시, 시드, 명령, 스폰 번호, 좌표와 방향을 고정한다. 두 맵의 X·Y와 yaw는 일치시키며 Z는 각 지형에서 발 주변 최고 높이를 기준으로 맞춘다. 초기 관절을 고정하고 관측 잡음과 로봇 마찰 무작위화를 끈다.
- 기본 시험은 78개 출발점에서 맵 중심 기준 0°부터 45°씩 8방향으로 출발한다. 서기, 전진, 좌회전, 우회전, 후진, 정지를 3초씩 수행한다. 첫 종료 이후 기록은 제외한다. 바깥을 향할 때 정상 이동 중이라도 ±9.4 m를 넘으면 이탈로 집계한다. 이탈과 접촉은 구분해 해석한다.
- 장애물 시험은 기존 obstacle_scenarios에서 중복을 제외한 돌·통나무 경로다. 0.4 m/s 전진 명령을 최대 12초간 적용한다. obstacle_metrics가 몸체 중심의 중앙 통로 횡단과 반대편 도달 여부를 판정한다. 발별 통과 판정은 아니다. 횡단 뒤 실패할 수도 있으므로 12초 완주와 구분한다.
- `refined/`, `smooth/`에 각 배치 JSON과 0번 환경의 대표 영상, 장애물 중심 RayCaster 측정값, GPU 0 사용량을 기록한다. 주행 영상은 첫 종료 직전까지만 저장한다. 속도는 카메라와 인코딩을 포함한 제어 스텝/초다.
- `trials.csv`는 같은 시험 ID의 양쪽 결과를 연속으로 저장한다. `summary.json`은 완주가 바뀐 쌍과 맵별 통계다. 평균 오차와 기울기는 첫 종료 전까지 관측 시간이 다를 수 있어 완주율과 함께 읽는다.
- 이 비교는 20 × 20 m PostFire 바닥 변경의 영향을 확인하는 시험이다. 10×10 혼합 지형 2117의 85% 목표와 분리한다.

## NVIDIA 10×20에서 학습한 3,000회 모델의 Smooth 단독 시험

기존 실행 폴더 `20261215_120810_train_Wlp8qwhx/model_2999.pt`를 해시로 확인한다. 최근 150회 기반 실험으로 자동 전환하지 않는다. 아래 명령은 어느 폴더에서든 필요한 것만 실행한다.

```bash
runner="$HOME/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_smooth.sh"
bash "$runner" check
bash "$runner" play
bash "$runner" play yaw_045_031
bash "$runner" eval
```

- `check`는 CPU로 모델과 맵을 확인한다. `play`는 기본 출발점, 경사 출발점, 돌, 통나무 순으로 한 대를 따라간다. 영상을 저장하지 않는다. 특정 시험은 `yaw_각도_출발점` 또는 `obstacles_번호`로 지정한다. 숫자는 세 자리로 채우고 출발점은 000~077, 장애물 경로는 000~032다. 각도는 맵 중심을 향하는 방향 기준으로 000부터 315까지 045 단위다.
- `play`와 `eval` 모두 `Spot_STEP2_refined_smooth.usdc`의 `/World/PostFireWorld`를 참조한다. 검사 와이어와 카메라는 제외한다. 장면의 원래 지면과 돌·통나무·그루터기·낙엽 충돌체 27개를 사용한다. 합본 메시는 RayCaster 전용이다. 기존 지면 비교와 출발 조건은 같지만 충돌체 구성과 물리 재질이 달라 결과는 구분한다.
- `eval`은 GUI 없이 일반 주행 624건과 장애물 33건을 분리해서 집계한다. 학습 중이면 `wait-play` 또는 `wait-eval`로 잠금이 풀릴 때까지 기다릴 수 있다.
- 결과는 `~/fire_digger_rl_logs/rsl_rl/spot_vision_rough/<시각>_smooth3000_<고유값>/`의 `plan.json`, `trials.csv`, `summary.json`, 배치별 JSON·NPZ로 저장된다. NPZ 키는 시험 ID다. 열은 실제 x·y·yaw, 기울기(도), 명령 vx·vy·wz, 관측 vx·vy·wz, 적분한 목표 x·y·yaw 순이며 한 행은 0.02초다. 속도는 m/s 및 rad/s, yaw는 rad 단위다.
- `opposite`는 일반 완주 시 실제 변위와 명령을 적분한 목표 변위의 내적이 음수인 경우다. `stop_mps`는 마지막 1초의 평균 이동 속력이다. 이 지표는 기존 완주 판정을 변경하지 않는다. 경계 이탈은 외향 주행에서도 발생할 수 있다.

## 경사지 스폰 대조 시험

```bash
runner="$HOME/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_smooth.sh"
bash "$runner" spawn-check
bash "$runner" spawn-eval
bash "$runner" spawn-play
```

- `spawn-check`는 CPU에서 3,000회 모델, 입력 해시, 657개 시험 조건, 네 발의 기하학적 여유를 확인한다. 물리 시뮬레이션을 실행하지 않는다.
- `spawn-eval`은 `20261215_135325_smooth3000_GRjabsNF`의 일반 277/624, 장애물 횡단 5/33과 대조한다. 당시와 같은 `collision_mesh.usd`와 `litter_collision.usd`를 쓴다. 출발 XY·yaw, 관절, 속도, 명령, 시드, 판정 기준은 고정한다. 기존 반경 0.6m 내 최고점 + 0.55m 수평 스폰 대신 네 발 아래 지면을 삼각형 보간해 롤·피치·높이를 맞춘다. 최종 높이는 반경 35mm 발 구와 25° 경사를 고려해 4mm 여유를 더한다. 워밍업이나 접촉 유예는 없다.
- 결과 폴더 `*_smooth3000_spawn_*/`의 `plan.json`에는 시험별 위치와 쿼터니언(wxyz)이 있다. `spawn_comparison.json`에는 일반 완주와 장애물 통과의 개선·악화 ID, 초기 정지 실패, 접촉, 이탈, 반대 방향 종료 건수가 있다. 두 값의 순서는 기존, 변경이다. 속도·도착점·정지 오차는 양쪽 모두 완주한 동일 시험끼리 비교한다.
- `spawn-play`는 기존 `play`와 같은 전체 PostFireWorld 장면에 변경한 자세를 적용한다. `spawn-play yaw_000_031`처럼 한 건만 확인할 수도 있다. 전체 장면은 합본 메시와 충돌체 구성이 달라 수치 비교는 `spawn-eval` 결과로 한다. 기존 `play`와 `eval`은 수평 스폰을 유지한다.

## Smooth v2 보행 시험

기존 Smooth 맵은 보존한다. 전체 장면은 `isaac_sim/postfire_world_refined_smooth_v2/Spot_STEP2_refined_smooth_v2.usdc`다. 통나무 8개와 그루터기 8개를 유지한다. `isaac_sim/rl/postfire_smooth_v2_walk.usda`는 이 두 그룹을 비활성화하고 `walk/collision_mesh.usd`로 지면과 돌 8개만 스캔한다. 낙엽 2곳의 무른 충돌은 유지한다. 잔불은 시각 표시용이다. Depth 회피와 경로 계획은 사용하지 않는다.

```bash
runner="$HOME/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_smooth.sh"
bash "$runner" v2-check
bash "$runner" v2-play
bash "$runner" v2-play yaw_315_004
bash "$runner" v2-eval
```

- `v2-check`는 시뮬레이터 없이 CPU로 모델, 스폰, 활성 충돌체 11개 및 스캔 메시의 정점과 삼각형을 확인한다.
- `v2-play`는 10×20 학습 3,000회 저장본 한 대로 완만한 경로, 오르막, 내리막, 돌 6.5cm, 돌 14.5cm 순으로 재생한다. 앞 세 경로는 명령을 적분한 목표 경로의 고도 변화 기준이다. 실제 이동 결과는 실행 후 확인한다. 영상은 별도로 저장하지 않는다.
- `v2-eval`은 기존 78곳 × 8방향에서 네 발 경사 맞춤 스폰으로 18초씩 시험하고 돌 직진 23건은 따로 집계한다. 장애물 번호는 v2 전용이다. v1과 비교할 때는 장애물 ID·출발점·방향을 함께 확인한다. 결과는 `~/fire_digger_rl_logs/rsl_rl/spot_vision_rough/*_smooth_v2_walk_*/`에 저장한다. 지형과 장애물이 달라 기존 맵 완주율과 구분한다.
- `v2_check.json`의 접근점은 지면 반경 40cm 내 최대 경사 15° 이내, 장애물 및 경계에서 75cm 이상 이격, 잔불까지 70~85cm인 후보점이다. 낙엽을 통과 가능하다고 가정했다. 실제 보행·굴착 검증은 별도로 필요하다.

맵이 없는 PC에서는 기존 Smooth 맵과 에셋을 준비한 뒤 아래 명령으로 한 번 생성한다. 기존 출력이 있으면 중단한다. USD 및 생성 데이터는 버전 관리에서 제외한다.

```bash
cd "$HOME/rokey3_ws/Fire_Digger"
usd=("$HOME"/IsaacLab/_isaac_sim/extscache/omni.usd.libs-*/)
LD_LIBRARY_PATH="${usd[0]}bin:${LD_LIBRARY_PATH:-}" PYTHONPATH="${usd[0]}:${PYTHONPATH:-}" \
  "$HOME/IsaacLab/_isaac_sim/python.sh" isaac_sim/create_refined_smooth_v2.py
```
