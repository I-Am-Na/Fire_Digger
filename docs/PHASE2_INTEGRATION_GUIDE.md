# Fire_Digger 2차 통합 실행 가이드 (3-PC 유선 LAN)

- **대상 환경:** GPU PC A (Isaac Sim) · GPU PC B (ROS 2 Jazzy) · 웹 PC (FastAPI + React)
- **기준 명세:** [INTERFACE_SPEC.md](./INTERFACE_SPEC.md) · [PRD.md](./PRD.md)
- **목적:** 빌드, 가상환경, `source`, 환경변수 설정이 전혀 되어 있지 않은 초기 상태를 가정하여 **3대 PC 전체의 2차 고도화 통합 실행 순서**, **정확한 터미널 명령어**, **각 단계의 역할 및 내부 코드 로직**을 한눈에 볼 수 있도록 정리합니다.

---

## 0. 3-PC 구성 및 권장 기동 순서

### 0.1 장비별 역할 및 네트워크 상수

| 장비 | OS / 런타임 | 주요 역할 | 기본 포트 / 통신 규약 |
| :--- | :--- | :--- | :--- |
| **웹 PC (개인 PC)** | OS 무관 (ROS 2 미설치) | FastAPI 백엔드(REST/WS/SQLite/경로 추천) + React 관제 대시보드 | Backend `:8000`, Frontend `:5173` |
| **GPU PC A** | Ubuntu 24.04 + Isaac Sim 5.1 | 산악 험지 USD 씬(`Smooth_Trees.usda`), 험지 RL 보행, Spot Arm 갈퀴 굴착 브리지, 카메라·센서 OmniGraph | Fast DDS (`ROS_DOMAIN_ID=116`) |
| **GPU PC B** | Ubuntu 24.04 + ROS 2 Jazzy | 사방 Depth 국소 회피 주행, 가상 열화상·잔불 탐지(OpenCV/YOLO), 2차 미션 FSM·굴착 Action 서버, MJPEG 스트리밍, 웹 브리지 | Fast DDS (`ROS_DOMAIN_ID=116`), MJPEG `:8080` |

> **공통 ROS 2 네트워크 규약 (PC A · PC B 필수 동일 적용)**
> - `ROS_DOMAIN_ID=116`
> - `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` (Fast DDS)
> - `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`
> - PC B의 모든 ROS 2 노드는 **`use_sim_time:=true`** 적용 (PC A Isaac Sim의 `/clock` 동기화)

### 0.2 권장 기동 순서

```text
[1] 웹 PC (Backend → Frontend)
       │  (웹 백엔드가 먼저 떠 있으면 PC A 탑뷰 맵 자동 업로드 & PC B 브리지 즉시 연결)
       ▼
[2] GPU PC A (Isaac Sim → 맵 열기 → 탑뷰 추출 → Spot·굴착 브리지 → 전면/사방 센서 → Play → 열화상 뷰어)
       │  (/clock, /odom, /tf, /camera/*, /spot/*/depth, /excavate/arm_status 발행 시작)
       ▼
[3] GPU PC B (ROS 2 빌드 → [T1] 주행·회피 → [T2] 비전·MJPEG → [T3] 미션·굴착 서버 → [T4] 웹 브리지)
       │
       ▼
[4] 브라우저 접속 (http://<WEB_IP>:5173) → 관제 및 9단계 풀사이클 실행
```

### 0.3 사전 확인 (Git 미포함 대용량 파일)

Git에 커밋되지 않는 대용량 에셋 및 모델 가중치가 각 PC에 배치되어 있는지 먼저 확인합니다.

- **PC A:**
  - 2차 험지 맵: `isaac_sim/postfire_world_refined_smooth_v2_low/effects_litter/Smooth_Trees.usda`
  - 험지 RL 보행 정책: `isaac_sim/rl/checkpoints/curriculum_phase5_best.pt`
- **PC B:**
  - 지형 높이맵 (바닥 제거용): `isaac_sim/postfire_world_refined_smooth_v2_low/terrain_height.npy`
  - 연기 탐지 YOLO 가중치: `ros2_ws/src/ember_vision/best.pt`

---

## 1. 웹 PC (개인 PC) — 초기 설치 및 실행

ROS 2가 설치되어 있지 않아도 실행됩니다. 아래 예시에서 `<WEB_IP>`는 웹 PC의 유선 LAN IP(기본 예시 `10.10.0.3`), `<PC_B_IP>`는 PC B의 유선 LAN IP로 치환하세요.

### 1-1. Backend (FastAPI + SQLite + WebSocket 브로커)

#### 역할 및 내부 로직
- **`web/backend/main.py`:** REST API(`/api/missions`, `/api/embers`, `/api/map`, `/api/path/*`, `/api/vision/algorithm`)와 정적 파일(`/static/maps`, `/static/snapshots`) 서빙을 담당합니다.
- **`web/backend/database.py`:** SQLite(`web/backend/data/fire_digger.db`)에 `missions`와 `embers` 메타데이터 및 스냅샷 URL 경로만 저장합니다. 의심 열원(`suspect`)은 수평 거리 `0.5 m` 이내 중복을 제거하고, 굴착 후 확정(`confirmed`) 수신 시 `0.8 m` 이내 의심 레코드를 승격(promote)합니다.
- **`web/backend/ws_manager.py`:** PC B(`api_bridge_node`)용 `/ws/ros`와 브라우저용 `/ws/client` WebSocket을 중계합니다. PC B의 2초 주기 `heartbeat`를 감시(6초 미수신 시 연결 끊김 판정)하며, 로봇 포즈·미션 FSM 상태·신규 열원 알림을 모든 클라이언트에 브로드캐스트합니다.
- **`web/backend/path_planner.py`:** 2차 경로 추천 순수 알고리즘을 제공합니다.
  - `optimize_tsp`: 사용자가 찍은 다중 지점을 **Nearest Neighbor + 2-opt**로 최단 순회 경로 정렬.
  - `generate_boustrophedon_coverage`: 지정 영역에 **ㄹ자(Boustrophedon) 커버리지 경로**를 생성하며, 기탐색 지점(`visited_points`)을 제외하는 옵션을 지원합니다.

#### 최초 설치 및 실행 명령어 (터미널 1)

```bash
cd ~/Fire_Digger/web/backend

# 1) 최초 1회: Python 가상환경 생성 및 패키지 설치
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2) 서버 실행 (외부 PC 접속 허용: 0.0.0.0:8000)
uvicorn main:app --host 0.0.0.0 --port 8000
```

> **참고:** 이미 `.venv`를 만들었다면 다음부터는 `source .venv/bin/activate` 후 `uvicorn main:app --host 0.0.0.0 --port 8000`만 실행하면 됩니다.

---

### 1-2. Frontend (React + Vite + TypeScript + Tailwind CSS)

#### 역할 및 내부 로직
- **2D 탑뷰 맵 관제 캔버스:** 백엔드 `GET /api/map`에서 받은 `topview_map.png`와 메타데이터(`origin_x`, `origin_y`, `resolution`, `height_px`)를 이용해 **World(m) ↔ 맵 픽셀 좌표 변환**을 프론트엔드에서 단독 수행합니다.
- **실시간 상태 및 제어:** `/ws/client`를 통해 로봇 실시간 위치·방향, FSM 상태(`IDLE`/`PATROL`/`APPROACH`/`EXCAVATE`/`VERIFY`), 의심/확정 열원 마커를 갱신하고, 경로 추천(TSP/ㄹ자), 미션 시작/중단, 탐지 알고리즘 전환(`opencv` ↔ `yolo`), 굴착 전/후 스냅샷 비교 모달을 제공합니다.
- **듀얼 MJPEG 영상:** PC B의 `web_video_server`(`:8080`)에서 `/camera/rgb`와 `/camera/thermal_fake`를 HTTP MJPEG로 직접 수신해 표시합니다.

#### 최초 설치 및 실행 명령어 (터미널 2)

```bash
cd ~/Fire_Digger/web/frontend

# 1) 최초 1회: 환경변수 파일(.env) 생성 및 IP 수정
cp .env.example .env
```

`.env` 파일을 열어 실제 유선 LAN IP에 맞게 수정합니다.

```env
# 웹 PC FastAPI 백엔드 주소
VITE_API_BASE_URL=http://<WEB_IP>:8000

# PC B web_video_server HTTP MJPEG 주소
VITE_MJPEG_BASE_URL=http://<PC_B_IP>:8080

# RGB / 가상 열화상 ROS 2 토픽명
VITE_RGB_STREAM_TOPIC=/camera/rgb
VITE_THERMAL_STREAM_TOPIC=/camera/thermal_fake
# RGB 영상이 안 나올 경우 sensor_data 로 지정
VITE_RGB_STREAM_QOS=
```

이후 의존성 설치 및 개발 서버를 실행합니다.

```bash
# 2) 최초 1회: Node 패키지 설치
npm install

# 3) 프론트엔드 개발 서버 실행 (0.0.0.0:5173)
npm run dev
```

브라우저에서 `http://<WEB_IP>:5173` (로컬은 `http://localhost:5173`)으로 접속합니다.

---

## 2. GPU PC A (Isaac Sim) — 2차 통합 전체 실행 순서

> **경로 안내:** 아래 경로는 PC A 기준 `~/rokey3_ws/Fire_Digger`로 표기되어 있습니다. 저장소 경로가 다르면 해당 경로로 치환하세요.

### 단계 1. 터미널에서 Isaac Sim 실행

```bash
cd ~/rokey3_ws/Fire_Digger
export ROS_DOMAIN_ID=116
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
# (선택) 웹 PC IP가 기본값(10.10.0.3)과 다르면 탑뷰 맵 자동 업로드를 위해 지정
export FIRE_DIGGER_WEB_API_URL=http://<WEB_IP>:8000

bash isaac_sim/launch_isaac.sh
```

- **역할 및 내부 로직 (`isaac_sim/launch_isaac.sh`):**
  - 시스템 ROS 2(Python 3.12)의 `PYTHONPATH`, `LD_LIBRARY_PATH`, `AMENT_PREFIX_PATH`가 Isaac Sim 내장 Python 3.11용 `rclpy`와 충돌하지 않도록 프로세스 단위로 격리(`unset`)합니다.
  - Isaac Sim 내장 CUDA/cuDNN(`libcudnn.so.9` `LD_PRELOAD`) 및 `isaacsim.ros2.bridge/jazzy/lib` 경로를 연결한 뒤 `ROS_DISTRO=jazzy`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, `ROS_DOMAIN_ID=116`으로 Isaac Sim을 기동합니다.

---

### 단계 2. 2차 험지 맵 열기

Isaac Sim 상단 메뉴에서 **`File → Open`** 을 클릭하고 아래 USD 파일을 엽니다.

```text
/home/rokey/rokey3_ws/Fire_Digger/isaac_sim/postfire_world_refined_smooth_v2_low/effects_litter/Smooth_Trees.usda
```

> **주의:** 맵을 연 직후 **아직 Play 버튼을 누르지 마세요.**

- **역할 및 내부 로직:**
  - 경사 산악 험지 지형, 나무·바위 장애물, 낙엽 더미(`soil_cover`), 매립 잔불(`buried_ember_zone`) 및 하부 노출 잔불(`exposed_ember`) 시맨틱 라벨이 구성된 2차 통합 시뮬레이션 씬을 스테이지에 로드합니다.

---

### 단계 3. Script Editor 열기

Isaac Sim 상단 메뉴에서 **`Window → Script Editor`** 를 엽니다.  
이후 **단계 4 ~ 7**의 Python 파일을 Script Editor에서 **순서대로 열고 각각 `Run`** 을 클릭합니다.

---

### 단계 4. 탑뷰 지도 추출 (필요시)

Script Editor에서 열고 **`Run`**:

```text
/home/rokey/rokey3_ws/Fire_Digger/isaac_sim/export_topview_map.py
```

- **역할 및 내부 로직:**
  - 지형 프림(`/World/PostFireWorld/Terrain` 등)의 Bounding Box를 자동 감지하고 상공(`60 m`)에 직교 카메라(`/World/TopviewMapCam`)를 배치해 2D 탑뷰 이미지(`topview_map.png`, 해상도 `0.05 m/px`)와 World↔픽셀 변환 메타(`map_meta.json`)를 생성합니다.
  - 결과는 `isaac_sim/maps/`에 저장되며, `AUTO_UPLOAD = True`가 켜져 있어 웹 PC 백엔드(`FIRE_DIGGER_WEB_API_URL`, 기본 `http://10.10.0.3:8000`)의 `POST /api/map`으로 자동 업로드됩니다. (웹 백엔드가 아직 안 떠 있다면 나중에 `topview_map.png`와 `map_meta.json`을 웹 PC의 `web/backend/static/maps/`에 복사하거나 백엔드 기동 후 다시 실행하면 됩니다.)

---

### 단계 5. Spot 로봇 및 굴착 브리지 실행

Script Editor에서 열고 **`Run`**:

```text
/home/rokey/rokey3_ws/Fire_Digger/isaac_sim/spot_arm_excavate_bridge.py
```

> **대기 필수:** 콘솔에 **로봇 생성 완료 로그가 출력될 때까지 기다린 후** 다음 단계로 진행하세요.

- **역할 및 내부 로직:**
  - **험지 RL 보행 (`LOCOMOTION = "rl"`):** 2차 공식 체크포인트 `isaac_sim/rl/checkpoints/curriculum_phase5_best.pt`를 로드해 `200 Hz` 물리 / `50 Hz` 정책으로 경사 험지 보행을 수행하고, PC B에서 오는 `/cmd_vel`을 구독해 주행합니다. (0.5초 이상 명령 미수신 시 자동 정지)
  - **Spot Arm 갈퀴 장착 및 굴착 물리:** 팔 끝단에 볼트 체결형 4발 갈퀴(`RakePhysicsCollider`)를 구성하고 `Smooth_Trees` 장면의 낙엽 더미(`LitterRake`)와 물리적으로 연동합니다.
  - **2-Link IK + 힘/순응(Admittance) 제어:** 경사면에서는 월드 수직 하강 목표를 차체 자세로 역변환해 2-Link 해석적 IK로 관절 각도를 산출합니다. 접촉 센서와 토양 침투 반력 모델을 결합해 1차 얕은 쓸기(`12 N`)·2차 깊은 파기(`28 N`) 수직 반력을 유지하며, 수평 저항이 `115 N`을 넘거나 접지 실패 시 `OBSTRUCTED`를 보고합니다.
  - **ROS 2 굴착 브리지:** PC B의 `/excavate/arm_command`(`POSITION`, `HOLD`, `RETRACT`, `EXPOSE`)를 구독해 팔 동작과 낙엽 제거(`EXPOSE`)를 실행하고, `/excavate/arm_status`(20Hz)로 상태(`STOWED`/`POSITIONING`/`PLANTED`/`RETRACTING`/`OBSTRUCTED`)와 관절 추종 오차를 발행합니다.

---

### 단계 6. 전면 카메라 및 ROS 센서 그래프 구성

Script Editor에서 열고 **`Run`**:

```text
/home/rokey/rokey3_ws/Fire_Digger/isaac_sim/runtime/setup_sensor_graph.py
```

- **역할 및 내부 로직:**
  - Spot 몸체(`/World/Spot/.../body`, 즉 `base_link`) 전방에 카메라(`camera_link` → `camera_optical_frame`)를 부착하고 OmniGraph(`/World/ROS_SensorGraph`)를 생성합니다.
  - **발행 토픽 (`INTERFACE_SPEC` 1.1절 규약):**
    - `/camera/rgb` (`rgb8`, 640×480, `BEST_EFFORT`)
    - `/camera/depth` (`32FC1`, m, 640×480, `BEST_EFFORT`)
    - `/camera/semantic` (`32SC1`, 640×480, `BEST_EFFORT`) 및 `/camera/semantic_labels` (`RELIABLE` + `TRANSIENT_LOCAL`)
    - `/camera/camera_info` (`BEST_EFFORT`)
    - `/odom` (`BEST_EFFORT`, Spot 몸체 포즈 차분으로 선/각속도 계산), `/tf` (`odom → base_link`), `/tf_static` (`base_link → camera_link → camera_optical_frame`), `/clock`

---

### 단계 7. 사방 장애물 회피 카메라 구성

Script Editor에서 열고 **`Run`**:

```text
/home/rokey/rokey3_ws/Fire_Digger/isaac_sim/runtime/spot_avoid_sensors.py
```

- **역할 및 내부 로직:**
  - Spot 몸체 전(`front`)·후(`back`)·좌(`left`)·우(`right`) 4방향에 수평 시야각 약 `105°`의 회피 전용 Depth 카메라를 장착합니다. (장착 좌표는 PC B `depth_avoid_nav.yaml`과 일치)
  - OmniGraph(`/World/ROS_AvoidDepthGraph`)를 생성해 DDS 대역폭 보호용 `320×240` 해상도(`32FC1`, `BEST_EFFORT`, ~10Hz)로 `/spot/{front,back,left,right}/depth` 및 `/spot/{front,back,left,right}/camera_info`를 발행합니다.

> **주의:** 이후 `spot_arm_excavate_bridge.py`를 다시 실행하면 Spot 프림이 재생성되면서 부착된 카메라가 초기화되므로, 단계 6과 단계 7을 다시 실행해야 합니다.

---

### 단계 8. Play 클릭

Isaac Sim 왼쪽 툴바의 **`Play`** 버튼을 클릭합니다.

- **확인 사항:**
  - Spot 로봇이 지면 위에 안정적으로 기립하고 넘어지지 않는지 확인합니다.
  - 콘솔에 센서 그래프 및 브리지 초기화 에러가 없는지 확인합니다.

---

### 단계 9. 열화상 카메라 화면 실행 (PC A 현장 모니터링)

시뮬레이션이 **Play 중인 상태**에서 Script Editor로 열고 **`Run`**:

```text
/home/rokey/rokey3_ws/Fire_Digger/isaac_sim/spot_thermal_view.py
```

- **역할 및 내부 로직:**
  - 단계 6에서 생성된 전면 카메라의 Replicator Render Product(RGB · 시맨틱 · Depth)를 공유 구독해 Isaac Sim 내부 창에 `[RGB + 탐지 표시(연기 YOLO / 열원 후보) | 시맨틱 온도 컬러 | 가상 열화상]` 3분할 실시간 뷰어를 띄웁니다.
  - PC A 화면에서 로봇 시야와 열원/연기 상태를 직관적으로 모니터링하기 위한 도구입니다. (종료 시 Script Editor에서 `builtins._fire_digger_thermal_view.cleanup()` 호출)

---

## 3. GPU PC B (ROS 2 Jazzy) — 초기 빌드 및 실행

### 3-0. 최초 1회: 의존성 설치, 경로 확인 및 ROS 2 빌드

빌드나 `source`가 전혀 되어 있지 않은 초기 상태에서 **딱 한 번** 수행합니다.

#### (1) 시스템 ROS 2 및 Python 의존성 설치

```bash
# ROS 2 Jazzy 필수 패키지 (MJPEG 서버, Nav2 메시지, TF, OpenCV 브리지, colcon)
sudo apt update
sudo apt install -y \
  ros-jazzy-web-video-server \
  ros-jazzy-nav2-msgs \
  ros-jazzy-cv-bridge \
  ros-jazzy-tf2-ros \
  ros-jazzy-message-filters \
  python3-colcon-common-extensions \
  python3-opencv \
  python3-numpy \
  python3-yaml

# api_bridge_node용 네트워크 라이브러리 및 YOLO 알고리즘 전환용 ultralytics
pip install --break-system-packages websockets httpx ultralytics
```

#### (2) 지형 높이맵 경로 확인 (`depth_avoid_nav.yaml`)

`ros2_ws/src/ember_navigation/config/depth_avoid_nav.yaml`의 `terrain_height_file` 항목이 PC B의 실제 저장소 경로와 일치하는지 확인합니다.

```yaml
# 기본값 (PC B 저장소가 ~/Fire_Digger 가 아닌 경우 실제 절대 경로로 수정)
terrain_height_file: "/home/rokey/Fire_Digger/isaac_sim/postfire_world_refined_smooth_v2_low/terrain_height.npy"
```

#### (3) ROS 2 워크스페이스 전체 빌드

```bash
cd ~/Fire_Digger/ros2_ws    # (PC B 실제 저장소 경로에 맞게 이동)
source /opt/ros/jazzy/setup.bash

# ember_interfaces(커스텀 Action/Service) 포함 전체 패키지 빌드
colcon build --symlink-install
```

- **빌드 역할 및 포함 패키지:**
  - `ember_interfaces`: 2차 전용 커스텀 Action(`ExcavateEmber.action`) 및 Service(`CaptureVerify.srv`) 인터페이스 컴파일.
  - `ember_navigation`: 사방 Depth 국소 회피 및 정밀 접근 노드.
  - `ember_vision`: 가상 열화상 생성, OpenCV/YOLO 잔불 탐지, 굴착 전/후 검증 어댑터.
  - `ember_mission`: 2차 통합 미션 FSM 및 후진 견인 굴착 Action 서버.
  - `ember_bridge`: ROS 2 ↔ 웹 백엔드 양방향 WebSocket/REST 브리지.

---

### 공통 환경 설정 (PC B에서 여는 모든 터미널마다 먼저 실행)

PC B에서는 **터미널 4개**를 열어 각 모듈을 실행합니다. **4개 터미널 모두** 명령어 실행 전에 아래 5줄을 먼저 입력합니다.

```bash
cd ~/Fire_Digger/ros2_ws    # (PC B 실제 저장소 경로에 맞게 수정)
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=116
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
```

---

### 3-1. [터미널 1] 주행 및 사방 Depth 국소 회피 (`ember_navigation`)

```bash
ros2 launch ember_navigation depth_avoid_nav.launch.py use_sim_time:=true
```

#### 역할 및 내부 로직
- **`map_to_odom_tf` (`static_transform_publisher`):** `map → odom` 정적 항등 TF(`0 0 0 0 0 0`)를 발행해 전 구간 좌표계를 `map`(= Sim World)으로 통일합니다.
- **`depth_avoid_nav_node`:** Nav2 대신 사방 Depth 카메라(`/spot/{front,back,left,right}/depth`)만으로 나무·바위 장애물을 회피하며 목표까지 주행하는 15Hz 제어 노드입니다.
  - **바닥 제거 & 자기 필터링 (`depth_projection.py`):** 2차 경사 지형에서는 `terrain_height.npy` 높이맵을 기준으로 지면 위 `0.35 ~ 1.5 m` 물체만 장애물로 추출(낮은 낙엽은 RL 보행으로 통과, 바위·나무 회피)하고 로봇 본체·접힌 팔/갈퀴 영역을 제거합니다.
  - **국소 회피 (`polar_histogram.py`, `avoid_planner.py`):** 72개 방향 빈(bin) 극좌표 히스토그램과 `1.5초` 장애물 메모리를 사용해 사각지대를 보완하며 안전 회피 경로와 속도(`/cmd_vel`)를 산출합니다.
  - **액션 서버 2종 제공:**
    - `/follow_waypoints`: 다중 웨이포인트 자율 순찰.
    - `/navigate_to_pose`: 목표 앞 `0.35 m`까지 Coarse 회피 주행 후, `fine_align.py`로 위치(`±0.25 m`)·방향(`±8°`) 3자유도 정밀 정렬.
  - **단일 발행자 규약:** 활성 Goal이 없을 때는 `/cmd_vel`을 주기 발행하지 않아 굴착 서버의 후진 견인 명령과 충돌하지 않습니다.

---

### 3-2. [터미널 2] 비전·가상 열화상·잔불 탐지·MJPEG 스트리밍 (`ember_vision`)

```bash
ros2 launch ember_vision vision.launch.py use_sim_time:=true \
  ground_truth_file:=$HOME/Fire_Digger/isaac_sim/postfire_world_refined_smooth_v2_low/effects_litter/embers_gt.json
```

> **정답 위치 파일(`ground_truth_file`)은 2차 통합에서 필수입니다.**
> - 지중 잔불(`buried_ember_zone`)은 `soil_cover`·낙엽에 덮여 카메라에 hot 라벨이 보이지 않습니다. 파일 없이 실행하면 그 자리에 열이 생성되지 않아 **열화상으로는 `suspect`를 탐지할 수 없습니다.**
> - 이 파일은 가상 열화상 센서(`thermal_sim_node`)의 열원 위치와 평가에만 쓰이며, 탐지 노드(`hotspot_detector_node`)에는 전달되지 않습니다.
> - **PC A에서 실행 중인 씬과 같은 배치의 파일**을 써야 합니다. 이 폴더는 Git에서 제외되어 있으므로, 처음 설정하거나 PC A에서 잔불 배치를 다시 만들었다면 `embers_gt.json`을 PC B의 같은 경로로 직접 복사합니다. 다른 씬의 파일(예: `isaac_sim/embers_gt.json`)을 쓰면 잔불이 없는 자리에 열이 생깁니다.
> - 확인: 비전 터미널의 `thermal_sim 시작: ... 정답 N개` 로그에서 `N`이 0이 아니어야 합니다.
>
> **선택 옵션:**
> - 낮 시간대(바위 오탐 테스트)로 바꾸려면: `time_of_day:=day` 추가

#### 역할 및 내부 로직 (런치 파일이 아래 5개 노드를 함께 기동)
1. **`thermal_sim_node`:** PC A의 `/camera/semantic`, `/camera/semantic_labels`, `/camera/depth`를 구독해 거리 기반 지수 열확산 모델(`dT(r) = peak_dT * exp(-r / length_m)`)을 적용합니다. 탐지용 32FC1 온도맵(`/thermal/image_raw`)과 관제용 `COLORMAP_INFERNO` 컬러 열화상(`/camera/thermal_fake`)을 발행합니다.
2. **`hotspot_detector_node`:** 열화상 + Depth + `camera_info` + TF를 결합해 의심 열원의 `map` 기준 3D 좌표를 산출합니다.
   - **동적 알고리즘 전환:** 기본 `threshold`(OpenCV 주변 대비 온도차 `3.0 K` 이상 컨투어 탐지)와 `yolo`(RGB 연기 YOLO `best.pt` + 열화상 열원 결합 탐지)를 런타임에 전환합니다.
   - **오탐·중복 방어:** 화면 끝·능선에 걸려 잘린 열원 배제(`reject_cut_off`), 최소 3프레임 연속 탐지(`min_hits: 3`), 자기 팔 깊이 차단(`0.60 ~ 5.0 m`), 반경 `1.0 m` 병합(`merge_radius_m`)을 수행합니다.
3. **`inspection_node`:** 굴착 전/후 ROI 온도 상승량(`rise_threshold_k`) 판정 및 로컬 비교 리포트를 저장합니다.
4. **`vision_spec_adapter_node`:** `ember_vision` 내부 토픽과 `INTERFACE_SPEC` 표준 인터페이스 사이의 경계 어댑터입니다.
   - `default_stage:=auto` 기준으로 노출 확정 온도(`180 °C` 또는 온도차 `120 K`) 미만 지중 잔불·연기는 `stage: "suspect"`로, 이상은 `stage: "confirmed"`로 분류해 `/ember/detected` 발행 및 `/tmp/fire_digger_snapshots/`에 스냅샷 저장.
   - `/vision/capture_verify` 서비스 제공: `BEFORE_EXCAVATE` / `AFTER_EXCAVATE` 요청 시 목표 지점을 카메라에 투영해 ROI 온도를 측정하고 굴착 전/후 스냅샷과 확정 여부를 반환.
   - `/vision/set_algorithm` ↔ `/vision/algorithm_status`: 웹에서 온 알고리즘 전환 요청을 처리하고 결과를 브리지에 통보.
5. **`web_video_server` (포트 `8080`):** `/camera/rgb`와 `/camera/thermal_fake` 토픽을 HTTP MJPEG 스트림으로 변환해 프론트엔드 브라우저에 직접 송출합니다.

---

### 3-3. [터미널 3] 2차 미션 FSM 및 굴착 Action 서버 (`ember_mission`)

```bash
ros2 launch ember_mission mission_manager.launch.py
```

#### 역할 및 내부 로직 (런치 파일이 아래 2개 노드를 함께 기동)
1. **`excavate_ember_server` (`/excavate_ember` Action 서버):**
   - `excavation_core.py`의 **20Hz 굴착 FSM**을 구동해 보행 베이스(`/cmd_vel`)와 로봇암(`/excavate/arm_command`)의 순서와 안전을 조율합니다.
   - **동작 시퀀스:** 목표 리치 검증(`0.22 ~ 0.90 m`, 횡방향 `±0.35 m`) → 정지 상태에서 팔 접지 지시(`POSITION`) → `PLANTED` 확인 후 자세 유지(`HOLD`) + 본체 저속 후진 견인(`/cmd_vel`, `-0.35 m/s`, yaw 편향 보정) → `0.25 m` 이상 견인 시 낙엽 제거 지시(`EXPOSE`) → 목표 견인 거리(`0.50 m`) 도달 시 정지 후 팔 복귀(`RETRACT`).
   - **안전 중단 로직:** 후방 Depth 장애물(`0.35 m` 이내), 본체 기울기 초과(`28°`), 팔 관절 오차 초과(`0.25 rad`) 또는 `OBSTRUCTED` 수신, 후진 정체(Stall), `/clock`·`/excavate/arm_status` 3초 이상 타임아웃 시 즉시 후진을 멈추고 팔을 접은 뒤 실패 사유(`error_code`)를 반환합니다.
2. **`mission_manager` (2차 통합 미션 FSM):**
   - `IDLE → PATROL → APPROACH → EXCAVATE → VERIFY` 상태를 관리하며 `/mission/state`를 발행합니다.
   - **동작 시퀀스:** `/mission/command`(`START`) 수신 시 `/follow_waypoints`로 순찰 시작 → `/ember/detected(stage="suspect")` 감지 시 순찰을 일시 중단하고 의심 지점 정면 `0.48 m` 포즈로 `/navigate_to_pose` 접근 → `/vision/capture_verify(BEFORE_EXCAVATE)` 촬영 → `/excavate_ember` 굴착(1회차 `0.05 m` 얕은 쓸기 → 미확정 시 2회차 이후 `0.15 m` 깊은 긁기, 최대 3회) → 카메라 시야 확보를 위해 `1.50 m` 관측 포즈로 후퇴 → `/vision/capture_verify(AFTER_EXCAVATE)` 재검증 → 확정 또는 최대 횟수 도달 후 잔여 웨이포인트 순찰 재개.

---

### 3-4. [터미널 4] ROS 2 ↔ 웹 백엔드 브리지 (`ember_bridge`)

```bash
ros2 launch ember_bridge bridge.launch.py \
  use_sim_time:=true \
  backend_http_url:=http://<WEB_IP>:8000
```

> **참고:** `<WEB_IP>`가 기본값 `10.10.0.3`이라면 `backend_http_url` 인자는 생략해도 됩니다.

#### 역할 및 내부 로직
- **`api_bridge_node`:** 네트워크 I/O(WebSocket 송수신·JPEG 멀티파트 업로드)를 별도 `asyncio` 스레드로 격리해, 네트워크 지연이 주행(15Hz)·굴착(20Hz) ROS 콜백을 막지 않도록 설계된 브리지입니다.
- **ROS → 웹:** `/odom`(8Hz 제한)·`/mission/state`·`/vision/algorithm_status`를 `ws://<WEB_IP>:8000/ws/ros`로 전송(2초 주기 heartbeat, 끊김 시 2초 간격 자동 재연결). `/ember/detected` 수신 시 PC B 로컬 임시 폴더(`/tmp/fire_digger_snapshots/`)의 RGB·열화상·굴착 전/후 스냅샷 JPEG를 읽어 `POST /api/embers`로 멀티파트 업로드(최대 3회 재시도).
- **웹 → ROS:** 브라우저에서 요청한 미션 시작/중단(`mission_command`)과 탐지 알고리즘 전환(`set_algorithm`) WS 이벤트를 각각 `/mission/command`와 `/vision/set_algorithm` ROS 2 토픽으로 발행합니다.

---

## 4. 통합 연동 정상 동작 확인 체크리스트

### 4.1 PC B에서 ROS 2 통신 점검 (새 터미널에서 공통 환경 설정 후 실행)

```bash
# 1) PC A 센서 토픽과 PC B 내부 토픽이 모두 보이는지 확인
ros2 topic list

# 2) 핵심 토픽 수신 주기(Hz) 확인
ros2 topic hz /clock /odom /camera/rgb /spot/front/depth /excavate/arm_status

# 3) 2차 핵심 Action / Service 서버 등록 확인
ros2 action list
# 기대 출력: /follow_waypoints, /navigate_to_pose, /excavate_ember

ros2 service list | grep capture_verify
# 기대 출력: /vision/capture_verify
```

### 4.2 웹 관제 대시보드 점검 (`http://<WEB_IP>:5173`)

1. **연결 상태:** 상단 ROS 연결 상태 배지가 정상(연결됨)으로 표시되는지 확인합니다.
2. **2D 탑뷰 맵:** `Smooth_Trees` 탑뷰 이미지와 로봇 실시간 위치·방향 아이콘이 표시되는지 확인합니다.
3. **듀얼 영상:** 우측/하단 영상 패널에 RGB(`/camera/rgb`)와 가상 열화상(`/camera/thermal_fake`) MJPEG 스트림이 실시간으로 나오는지 확인합니다.
4. **2차 풀사이클 테스트:**
   - 맵에 다중 지점을 찍고 **TSP 최단 경로** 또는 **ㄹ자 커버리지 경로** 추천 클릭 → **미션 시작**
   - 탐지 알고리즘 토글(**OpenCV ↔ YOLO**) 전환 시 상태 반영 확인
   - 로봇이 순찰(`PATROL`) 중 지중 잔불 의심 구역(`suspect`)을 발견하면 접근(`APPROACH`) → 굴착(`EXCAVATE`) → 후퇴 및 재검증(`VERIFY`) → 확정(`confirmed`) 마커 및 굴착 전/후 스냅샷 비교 뷰어 표시 확인

---

## 5. 자주 발생하는 문제 및 트러블슈팅

| 증상 | 주요 원인 | 해결 방법 |
| :--- | :--- | :--- |
| **PC B에서 `ros2 topic list`에 PC A 토픽이 안 보임** | Domain ID·RMW·서브넷 설정 불일치 또는 방화벽 차단 | PC A·B 모두 `ROS_DOMAIN_ID=116`, `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET` 확인. `ping <상대_IP>` 확인 및 Ubuntu `ufw` 임시 비활성화/UDP 허용. |
| **`depth_avoid_nav_node`가 경사면을 장애물로 오인해 멈춤** | `terrain_height_file` 경로가 PC B 실제 경로와 다름 | `ros2_ws/src/ember_navigation/config/depth_avoid_nav.yaml`의 `terrain_height_file`을 PC B의 실제 `terrain_height.npy` 절대 경로로 수정 후 재실행. |
| **프론트엔드에서 열화상은 나오는데 RGB 영상만 검은 화면** | `/camera/rgb`가 `BEST_EFFORT` QoS여서 `web_video_server` 기본 `RELIABLE` 구독과 불일치 | `web/frontend/.env`에 `VITE_RGB_STREAM_QOS=sensor_data`를 설정하고 프론트엔드 재시작. 그래도 안 되면 PC B에서 `ros2 run topic_tools relay /camera/rgb /camera/rgb_reliable` 실행 후 `.env`의 `VITE_RGB_STREAM_TOPIC=/camera/rgb_reliable`로 변경. |
| **웹 UI에 탑뷰 맵 대신 기본(placeholder) 맵이 보임** | PC A `export_topview_map.py` 실행 시 웹 백엔드가 꺼져 있었거나 IP가 다름 | 웹 백엔드 실행 후 PC A에서 `FIRE_DIGGER_WEB_API_URL=http://<WEB_IP>:8000`으로 다시 실행하거나, `isaac_sim/maps/{topview_map.png,map_meta.json}`을 웹 PC의 `web/backend/static/maps/`로 수동 복사. |
| **`api_bridge_node`에서 `ModuleNotFoundError: websockets` 또는 `httpx`** | PC B Python 패키지 미설치 | `pip install --break-system-packages websockets httpx` 실행 후 터미널 4 재실행. |
| **YOLO 알고리즘 전환 시 오류 발생** | `ultralytics` 미설치 또는 `best.pt` 누락 | `pip install --break-system-packages ultralytics` 설치 및 `ros2_ws/src/ember_vision/best.pt` 파일 존재 확인. |
| **PC A에서 로봇 스크립트를 다시 돌렸더니 카메라 토픽이 끊김** | `spot_arm_excavate_bridge.py` 재실행 시 `/World/Spot`이 재생성되어 카메라 프림 삭제됨 | Script Editor에서 `setup_sensor_graph.py`(단계 6)와 `spot_avoid_sensors.py`(단계 7)를 순서대로 다시 `Run` 후 `Play`. |
