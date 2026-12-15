# PC A · Vision 야간 학습

## v2 보상·복구 비교 실험

아래 명령은 `~/Documents/Fire_Digger_공유/Spot_Vision_Night_v2/`를 사용한다. 환경 변수를 생략하면 기존 v1 폴더를 사용한다. 두 실행은 각각 별도로 잠그므로 같은 GPU에서 동시에 시작하지 않는다.

```bash
SPOT_NIGHT_PROFILE=v2 bash ~/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_night.sh check
SPOT_NIGHT_PROFILE=v2 bash ~/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_night.sh start
SPOT_NIGHT_PROFILE=v2 bash ~/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_night.sh status
```

- 평지 150회 모델과 v1의 첫 800회 맵·시드 순서를 사용한다. 100회 구간당 220초라면 초기 검증 포함 약 31분이다. 시간 제한 없이 800회에서 끝난다.
- 훈련에서 이동·회전 추종 오차의 지수 함수 분모를 각각 0.25 m/s, 0.5 rad/s로 설정한다. 관절 가속도 감점은 설정에서 선택한 관절에 한정한다.
- 훈련 중 구역 또는 맵 이탈은 실패로 종료한다. 두 조건이 겹쳐도 1점만 감점한다(가중치 −50 × 제어 주기 0.02초). 실제 에피소드 시간 제한은 유지한다.
- 100회마다 2116의 100건을 검증한다. 기준을 벗어난 모델은 최고 후보에서 제외한다. v2는 300·600회에만 복구하며, 그 사이에는 기준을 벗어나도 가중치를 유지한 채 후보 학습을 계속한다. v1도 복구 대상을 최고 후보로 동시에 선정하지 않는다.
- 800회 후 `best.json`의 `best_path`를 확인한다. v2의 `final.json`에는 구간 검증 결과와 `holdout: false`가 기록된다. 독립 맵 2117 성능은 별도 평가가 필요하다.

## v1 기본 실행

우분투에서 전원과 인터넷을 연결하고 덮개를 열어 둔다. 학습 중 로그아웃이나 재부팅을 피한다. 화면 잠금은 가능하다. 아래 첫 명령은 CPU 입력 검사 후 실제 학습 절차를 시작한다. 초기 검증이 먼저 진행된다.

```bash
bash ~/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_night.sh start
```

이미 진행 중이면 중복 실행을 거부한다. 같은 명령으로 중단된 구간을 재개한다. 50회 단위로 정책과 옵티마이저를 읽으며 시뮬레이션 상태와 난수열은 다시 시작한다. 정전 후에는 직접 명령을 다시 실행한다. 학습 동안 systemd-inhibit으로 유휴 절전을 억제한다.

## 상태 확인

```bash
bash ~/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_night.sh status
bash ~/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_night.sh remote
```

두 번째 명령은 Codex 서버의 연결 상태만 읽는다. connected가 표시되어도 휴대폰에서 직접 확인한다. ChatGPT 계정의 다중 인증을 활성화한 뒤 PC A에서 codex remote-control pair를 실행해 본인 휴대폰을 연결한다. 단기 코드는 공유하지 않는다. 연결 권한은 상태 조회 이외의 작업도 허용할 수 있다. 원격 사용을 마치면 PC A에서 codex app-server daemon disable-remote-control 명령으로 해제할 수 있다.

휴대폰에서 IsaacSim01의 Fire_Digger 작업을 열고 “bash ~/rokey3_ws/Fire_Digger/isaac_sim/rl/run_vision_night.sh status 실행해서 회차와 완주율, 오류만 알려줘”라고 요청한다. 퇴실 전 모바일 데이터로 시험한다. 원격 연결이 끊겨도 로컬 학습은 계속된다.

## 시험 기준

- Spot Vision 평지 150회에서 시작한다. 장착 모델과 64대, 평지 10대, 고정 초기 관절과 마찰을 사용한다. 추가 하중 무작위화와 동영상 녹화는 적용하지 않았다.
- 100회씩 30구간 동안 훈련 맵 116~118을 순환한다. 200·500·1000·1500·2200·3000회까지 각각 최대 레벨 2·4·6·8·8·10이다. 5단계는 장애물 표본을 늘린다.
- 매 100회에 검증 맵 2116의 100구역을 같은 방향 배정으로 비교한다. 완주율을 우선하고 접촉 수와 속도 오차를 비교한다. 평지 완주, 추락, 추종 오차의 허용 범위를 넘거나 최고 대비 완주가 4건 이상 감소하거나 접촉이 6건 이상 늘면 최고 후보와 가중치로 복귀한다. 회차는 시도 합계이므로 선택 모델의 학습량과 다를 수 있다.
- 첫 200회는 가중치를 유지한다. 이후 이동·회전 오차 또는 장애물 완주와 접촉 통계에 따라 속도 추종 또는 발 높이 중 한 항목만 5%씩 최대 25% 높인다. 하중 지지와 기존 패널티는 고정한다. 이 기준은 실험용이다.
- 마지막에 독립 맵 2117의 100구역 8방향에서 원본과 후보를 평가한다. 원본이 그대로 선택되면 중복 평가를 생략한다. 실제 PostFire 성능은 별도 확인해야 한다.
- 결과는 ~/Documents/Fire_Digger_공유/Spot_Vision_Night_v1 아래에 있다. history.csv는 구간별 검증, best.json의 best_path는 최고 모델 경로, final.json은 독립 검증 결과다. 시작 모델을 덮어쓰지 않는다. 각 round 폴더에 원본 로그와 모델이 남는다.
