# Fire Digger 3차 통합 실행 가이드

이 가이드는 Isaac Sim 5.1의 Standalone V3로 웹 관제, Spot 순찰, 잔불 탐지, 굴착, 물 분사와 진압 확인까지 시연하는 절차를 다룹니다. PC A에서 `run_standalone_v3.sh` 한 번으로 맵과 로봇, 센서, 분사 장치를 준비합니다. Isaac Sim GUI나 Script Editor에서 같은 장면을 따로 실행하지 마세요.

## 시연 당일 실행 순서

| 순서 | 담당 | 실행할 작업 | 다음 단계로 넘어가는 기준 |
|---|---|---|---|
| 1 | 웹 PC | 백엔드와 프론트엔드 실행 | `/api/system/status` 응답과 대시보드 접속 확인 |
| 2 | PC A | `./run_standalone_v3.sh --check` 후 `./run_standalone_v3.sh --debug` | 지도 업로드 성공, 잔불 7개, Spot 기립과 분사 구독 완료 |
| 3 | PC B | 주행, 비전, 미션, 브리지를 각각 실행 | 비전 로그에 정답 7개, 웹에 ROS 연결 표시 |
| 4 | 웹 PC | 탐지 방식 선택, 웨이포인트 지정, 순찰 시작 | 로봇 위치와 영상 갱신, 잔불 탐지 및 진압 결과 확인 |

웹을 먼저 켜면 PC A의 첫 탑뷰 업로드를 바로 확인할 수 있습니다. 웹 연결이 늦어져도 PC A는 초기화를 계속하고 연결 실패 시 같은 이미지를 재전송합니다.

## 1. 최초 준비

세 PC 모두 3차 소화 기능이 포함된 코드로 맞춥니다. 예시는 Bash 기준이며 PC A는 `~/rokey3_ws/Fire_Digger`, PC B와 웹 PC는 `~/Fire_Digger`를 사용합니다. 경로와 IP는 실제 환경에 맞게 바꿉니다.

| 담당 | 준비 사항 |
|---|---|
| PC A | Isaac Sim 5.1 기본 설치 경로 `~/isaacsim`, 내장 ROS 2 Jazzy 브리지, Flow 확장과 Fire 프리셋, GPU 및 GUI 환경 |
| PC B | ROS 2 Jazzy, Fast DDS, 빌드된 `ros2_ws`, web_video_server, YOLO 실행 환경 및 가중치 |
| 웹 PC | Python 백엔드 가상환경, Node.js와 npm, 웹 서버 예시 IP `10.10.0.3` |
| 네트워크 | PC A·B 간 DDS 통신, 웹 PC의 8000·5173 포트, PC B의 영상 포트 8080 접근 확인 |

초기 의존성 설치와 ROS 워크스페이스 빌드는 [2차 통합 가이드](PHASE2_INTEGRATION_GUIDE.md)의 해당 PC 준비 절차를 참고합니다. 실행은 아래 V3 순서를 따릅니다. 토픽과 메시지 규격은 [인터페이스 명세](INTERFACE_SPEC.md)의 2.8절을 참고합니다.

### PC A에 별도로 배치할 파일

맵, 소화 키트, 모델 가중치는 Git만으로 준비되지 않습니다. 팀 공유본을 받아 아래 구조를 유지합니다.

| 저장소 기준 위치 | 내용 |
|---|---|
| `isaac_sim/postfire_world_refined_smooth_v2_low/` | Smooth_Trees 맵 전체와 참조 에셋. `effects_litter/` 아래에 원본 `embers_gt.json`, `vision_smooth.yaml`, `Smooth_Trees.usda` 필요 |
| `isaac_sim/rl/.assets/` | `spot.usd`, `spot_with_arm.usd`, `spot_stowed.usda` 및 참조 파일 |
| `isaac_sim/rl/.assets/suppression/` | `suppression_rig.py`, `suppression_kit.usda`와 관련 에셋 |
| `isaac_sim/rl/checkpoints/curriculum_phase5_best.pt` | Phase 5 험지 보행 정책 |
| `ros2_ws/src/ember_vision/` | PC A 열화상 창의 연기 탐지 모델 `model.pt` 또는 `best.pt` |

기본 YOLO Python은 `~/.venvs/fire-digger-yolo/bin/python`입니다. 위치가 다르면 PC A 실행 전에 `YOLO_PYTHON`, `YOLO_MODEL`을 지정합니다. Isaac Sim 설치 위치는 `ISAAC_ROOT`로 지정할 수 있습니다(단, 현재 Flow `Fire.usda` 프리셋 검색은 `~/isaacsim/extscache/omni.flowusd-*` 경로를 기준으로 하므로 기본 경로 또는 심볼릭 링크를 유지하세요). V3에서는 소화 키트가 필요하므로 `FIRE_DIGGER_SUPPRESSION_KIT=0` 설정을 해제합니다.

### PC A와 B의 열원 7개 맞추기

V3는 원본 USD를 보존하고 실행 세션에서 `Tree_06`, `Tree_07`과 두 나무의 충돌체, `Ember_02` 및 그 연기를 비활성화합니다. 매립 잔불은 00·01, 노출 잔불은 03·04·05·06·07입니다.

| 구분 | PC A | PC B |
|---|---|---|
| 입력 파일 | 원본 `embers_gt.json` 8개 유지 | 별도 `embers_gt_v3.json` 7개 지정 |
| 열원 처리 | V3가 PC A 열화상에서 02 제외 | 비전 노드가 지정된 파일의 좌표로 열화상 생성 |

두 파일 모두 `isaac_sim/postfire_world_refined_smooth_v2_low/effects_litter/`에 둡니다. PC B에 동일한 V2-low 지형이 있으면 V3용 JSON만 추가로 전달합니다. 원본 파일은 덮어쓰지 않습니다. PC B의 `depth_avoid_nav.yaml`에 있는 `terrain_height_file`도 실제 `terrain_height.npy` 경로와 일치해야 합니다.

PC B에서 전달받은 파일의 ID와 좌표를 원본과 비교합니다. 이 검사는 파일을 읽기만 합니다.

```bash
cd ~/Fire_Digger/isaac_sim/postfire_world_refined_smooth_v2_low/effects_litter
python3 - <<'PY'
import json
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))["embers"]

original = read("embers_gt.json")
v3 = read("embers_gt_v3.json")
assert sorted(e["id"] for e in original) == [f"Ember_{i:02d}" for i in range(8)]
assert v3 == [e for e in original if e["id"] != "Ember_02"]
print("V3 OK", len(v3), [e["id"] for e in v3])
PY
```

출력에 `V3 OK 7`이 있어야 합니다. 이 파일만 교체했다면 ROS 재빌드 없이 비전 노드를 다시 실행하면 됩니다.

## 2. 웹 PC 실행

**터미널 1 · 백엔드**

```bash
cd ~/Fire_Digger/web/backend
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

**터미널 2 · 프론트엔드**

아래 명령의 입력 안내에 PC B의 실제 유선 IP를 입력합니다. 기존 `.env`의 `VITE_WS_URL`을 별도로 지정했다면 같은 웹 백엔드를 가리키는지 확인합니다.

```bash
cd ~/Fire_Digger/web/frontend
read -rp 'PC B IP > ' PC_B_IP
export VITE_API_BASE_URL=http://10.10.0.3:8000
export VITE_MJPEG_BASE_URL="http://${PC_B_IP}:8080"
npm run dev
```

브라우저에서 [대시보드](http://10.10.0.3:5173)와 [백엔드 상태](http://10.10.0.3:8000/api/system/status)를 확인합니다. 브리지 실행 전에는 `ros_connected`가 `false`일 수 있습니다.

## 3. PC A 실행

새 터미널에서 저장소 루트로 이동합니다. 실행기가 Kit Python과 ROS 브리지 환경을 구성합니다. 별도로 PC B의 ROS 워크스페이스를 불러올 필요가 없습니다.

```bash
cd ~/rokey3_ws/Fire_Digger
export FIRE_DIGGER_WEB_API_URL=http://10.10.0.3:8000
export FIRE_DIGGER_DOMAIN_ID=116
./run_standalone_v3.sh --check
```

`[V3] 사전 검사 통과`를 확인한 뒤 실행합니다. 사전 검사는 앱을 띄우지 않으며 실제 렌더링, 네트워크, 보행까지 검증하지는 않습니다.

```bash
./run_standalone_v3.sh --debug
```

다음 로그를 확인합니다. 지도 업로드는 별도 스레드에서 처리하므로 출력 순서가 달라질 수 있습니다.

```text
[V3] 비활성화 완료 · Tree_06·07 (충돌체 포함), Ember_02 잔불·연기
[V3] 지도 업로드 성공 (200) · http://10.10.0.3:8000/api/map
[V3] 분사 준비 완료 · 소화 킷·노즐·Flow·잔불 7개 확인
[V3] PC A 열화상 · Ember_02 제외 · 열원 7개
[V3] Spot 기립 및 분사 구독 완료 · PC B 명령 대기
```

후방과 상공 화면은 하나의 Isaac Sim에서 제공하는 두 시점입니다. PC A 열화상 창은 로컬 확인용이며 웹의 탐지 결과는 PC B에서 생성합니다.

| 실행 옵션 | 용도 |
|---|---|
| 옵션 없음 | GUI 초기화 후 자동 Play |
| `--debug` | 추가 경로와 로딩 정보 출력 |
| `--check` | 파일, 소화 키트, Flow 프리셋, 잔불 및 열원 구성 검사 후 종료 |
| `--no-upload` | 탑뷰를 로컬에만 저장 |
| `--no-thermal` | PC A의 열화상·YOLO 창 생략. PC B 센서 전송은 유지 |
| `--no-play` | 초기화 후 수동 Play 대기 |
| `--headless` | GUI와 로컬 열화상 창 없이 실행. `--no-play`와 동시 사용 불가 |

## 4. PC B 실행

> **주의:** `ros2 launch pc_b_bringup.launch.py`는 기본값으로 V2 `embers_gt.json`(8개)을 사용합니다. V3 통합 시에는 아래 4개 터미널 실행을 사용하거나, `pc_b_bringup.launch.py` 실행 시 반드시 `ground_truth_file:=$HOME/Fire_Digger/isaac_sim/postfire_world_refined_smooth_v2_low/effects_litter/embers_gt_v3.json`을 명시하세요.

터미널 4개를 열고 **각 터미널에서 공통 설정**을 먼저 실행합니다. PC B의 모든 노드는 시뮬레이션 시간을 사용합니다.

```bash
cd ~/Fire_Digger/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=116
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
```

**터미널 1 · 주행 및 사방 Depth 회피**

```bash
ros2 launch ember_navigation depth_avoid_nav.launch.py use_sim_time:=true
```

**터미널 2 · 비전 및 열화상**

```bash
GT="$HOME/Fire_Digger/isaac_sim/postfire_world_refined_smooth_v2_low/effects_litter/embers_gt_v3.json"
ros2 launch ember_vision vision.launch.py use_sim_time:=true ground_truth_file:="$GT"
```

시작 로그에서 `정답 7개`를 확인합니다. 8개면 원본 파일이 지정됐을 가능성이 높습니다. 0개면 경로와 파일 읽기 오류를 확인합니다.

**터미널 3 · 미션 및 굴착 서버**

```bash
ros2 launch ember_mission mission_manager.launch.py
```

이 명령이 굴착 서버도 실행합니다. 별도 굴착 서버를 중복 실행하지 않습니다. V3의 `mission_manager.yaml`과 `excavate_ember.yaml`은 `use_sim_time: true`를 사용하며 기본 미션 설정은 `enable_suppression: true`입니다.

**터미널 4 · 웹 브리지**

```bash
ros2 launch ember_bridge bridge.launch.py use_sim_time:=true \
  backend_http_url:=http://10.10.0.3:8000
```

## 5. 통합 시연

1. 웹에서 ROS 연결, 탑뷰, 로봇 위치, RGB 및 열화상 영상이 갱신되는지 확인합니다.
2. 웹에서 OpenCV 또는 YOLO를 선택합니다. YOLO는 RGB 연기와 열화상 열원을 함께 사용합니다. PC A의 로컬 YOLO 화면만으로 PC B의 활성 모드를 판단하지 않습니다.
3. 웨이포인트를 지정하고 순찰을 시작합니다. 첫 시험은 매립 잔불 한 곳을 지나도록 설정합니다.
4. 의심 지점 등록 후 로봇이 접근하고 굴착하는지 확인합니다. 매립 잔불이 노출되면 PC A 로그에 `잔불 노출`이 표시됩니다.
5. 굴착 후 열원 확정, 물 분사, 진압 후 온도 재검증을 확인합니다. 웹에서 `진압 완료` 또는 `직접 확인 필요` 상태와 전후 영상을 확인합니다.

### 좌표 오차 확인

PC B 공통 설정을 적용한 별도 터미널에서 **순찰 시작 전** 아래 명령을 각각 실행합니다. 최초 보고와 굴착 명령은 이벤트 발생 시에만 수신할 수 있습니다.

| 확인 항목 | 명령 |
|---|---|
| 비전 노드에 적용된 파일 | `ros2 param get /thermal_sim_node ground_truth_file` |
| 활성 알고리즘과 준비 여부 | `ros2 topic echo /vision/algorithm_status --qos-durability transient_local --once` |
| 추적 중인 위치와 탐지 근거 | `ros2 topic echo /hotspot/suspects --field data` |
| 최초 보고 좌표 | `ros2 topic echo /ember/detected --field data` |
| 굴착 명령의 목표 좌표 | `ros2 topic echo /excavate/arm_command --field data` |
| 분사 진행 및 결과 | `ros2 topic echo /spray/status --field data` |

같은 미션의 같은 잔불을 기준으로 `position`, 최초 보고의 `x, y`, `EXPOSE`의 `target_map_xyz`를 시간순으로 비교합니다. 목표 좌표는 갈퀴가 실제로 접촉한 위치와 다를 수 있습니다. 기준 좌표는 map 프레임의 미터 단위입니다.

| 매립 잔불 | X | Y |
|---|---:|---:|
| Ember_00 | 0.747 | -7.454 |
| Ember_01 | -4.752 | 7.606 |

## 6. 반복 시연과 종료

**진압에 성공한 잔불을 다시 시험할 때** PC A의 Stop은 장면을 복원하지만 PC B의 `thermal_sim_node`는 이전 진압 좌표를 메모리에 유지합니다. 웹 DB 초기화도 이 목록을 지우지 않습니다.

1. 웹에서 미션이 종료되고 `IDLE`이 된 것을 확인합니다.
2. PC A에서 Stop을 누르고 `팔·호스·낙엽·잔불 초기화 완료` 로그를 확인합니다. Pause는 장면을 초기화하지 않습니다.
3. PC B 터미널 2에서 Ctrl+C로 비전 실행을 종료한 뒤 같은 터미널에서 V3 JSON을 지정한 비전 명령을 다시 실행합니다.
4. PC A에서 Play를 누릅니다. Spot 기립, PC B의 정답 7개, 영상 갱신, 웹의 탐지 모드를 다시 확인한 뒤 새 미션을 시작합니다.

시연을 마칠 때는 미션을 종료하고 PC A에서 Stop 후 창을 닫습니다. 종료 로그가 나온 뒤에도 실행 터미널이 돌아오지 않으면 해당 터미널에서 Ctrl+C를 한 번 누르고 프로세스 종료를 확인합니다. PC B와 웹 서버는 각 실행 터미널에서 Ctrl+C로 종료합니다.

## 7. 문제별 확인 순서

| 증상 | 먼저 확인할 내용 |
|---|---|
| 소화 키트 또는 Flow 검사 실패 | PC A의 `.assets/suppression/` 파일과 Isaac Sim의 `omni.flowusd` 설치 경로를 확인합니다. |
| 웹 탑뷰가 예전 상태 | `--no-upload` 사용 여부, 웹 IP, 업로드 200 응답과 `GET /api/map`의 `image_url`을 확인합니다. 탑뷰는 시작 시 로봇 배치 전에 한 번 촬영됩니다. 실행 중 수동 변경은 자동 반영되지 않습니다. |
| 로컬 탑뷰 위치가 다름 | V3는 `~/.cache/Fire_Digger/standalone_v3/maps/`에 `topview_map.png`와 `map_meta.json`을 저장합니다. |
| 없는 Ember_02가 고온으로 탐지됨 | PC A 실행 로그의 열원 7개와 PC B의 실제 `ground_truth_file`을 각각 확인합니다. 원본 8개 파일로 재시작하면 문제가 반복됩니다. |
| 반복 시연에서 연기만 보이고 열이 낮음 | 이전 진압 이력이 있는지 확인하고 6절 순서로 PC B 비전을 재시작합니다. |
| 열화상은 보이지만 웹 지도에 온도가 없음 | 탑뷰는 등록된 미션 열원에 온도 배지를 표시합니다. 선택한 미션, `/ember/detected` 수신과 웹 등록 상태를 확인합니다. 진압 후에는 상태 문구가 온도를 대신합니다. |
| 굴착 위치가 어긋남 | 5절의 세 좌표와 정지 중 로봇 위치 변화를 비교합니다. 같은 경로에서 탐지 방식을 바꿔 재측정합니다. |
| ROS 연결 또는 영상이 끊김 | 도메인 116, Fast DDS, PC A의 Play 상태, PC B의 `/clock` 수신, 웹의 PC B 영상 주소와 8080 포트를 확인합니다. |
