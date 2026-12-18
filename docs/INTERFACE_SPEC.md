# INTERFACE SPEC: Fire_Digger 통합 인터페이스 명세서

- **문서 버전:** v1.6 (SSOT — Single Source of Truth)
- **작성일:** 2026-12-10 · **최종 수정:** 2026-12-18 (v1.6 전 섹션 구현 동기화, 하단 변경 이력 참조)
- **기준 문서:** [PRD.md](./PRD.md)
- **목적:** 3-PC 유선 LAN 분산 환경(GPU PC A · GPU PC B · 개인 PC)에서 4인 병렬 개발 시 ROS 2 토픽/액션/서비스, HTTP MJPEG, WebSocket, REST API, SQLite 스키마 및 데이터 타입을 단일 계약으로 동결합니다.

---

## 0. 전역 규약 (Global Conventions)

### 0.1 환경 및 네트워크 상수

| 항목 | 표준 값 / 환경변수 | 비고 |
| :--- | :--- | :--- |
| **ROS 2 배포판 / RMW** | ROS 2 Jazzy / `rmw_fastrtps_cpp` (Fast DDS) | PC A · PC B 동일 적용 |
| **ROS Domain ID** | `ROS_DOMAIN_ID=116` | 유선 LAN 내 PC A ↔ PC B 동일 값 필수 |
| **시뮬레이션 시간** | `use_sim_time:=true` | PC B 전 노드 필수 적용 (`depth_avoid_nav`, `mission_manager`, `excavate_ember_server`, `ember_vision`, `api_bridge` 포함) |
| **FastAPI Backend** | `http://<WEB_IP>:8000` / `ws://<WEB_IP>:8000` | 개인 PC |
| **React (Vite) Frontend** | `http://<WEB_IP>:5173` | 개인 PC |
| **MJPEG Server** | `http://<PC_B_IP>:8080` | PC B (`web_video_server`) |

### 0.2 좌표계 및 TF 트리 규약 (REP-103 / REP-105)

```text
map  ──(static identity: 0 0 0 0 0 0)──▶  odom  ──(Isaac Sim GT)──▶  base_link  ──(static)──▶  camera_link  ──(static)──▶  camera_optical_frame
```

| 프레임 | 축 정의 | 발행 주체 | 비고 |
| :--- | :--- | :--- | :--- |
| `map` | X 전방, Y 좌측, Z 상방 (단위: m) | PC B `static_tf` | 1·2차 공통 `map == odom` 항등 변환 |
| `odom` | 시뮬레이션 World 원점 기준 (단위: m) | PC A Isaac Sim | Ground-Truth Odometry 기준 |
| `base_link` | 로봇 본체 중심 (X 전방, Y 좌측, Z 상방) | PC A Isaac Sim | 로봇 포즈 및 Nav2 기준 프레임 |
| `camera_link` | 전방 카메라 장착 위치 (X 전방, Y 좌측, Z 상방) | PC A Isaac Sim | 물리 마운트 프레임 |
| `camera_optical_frame` | **Z 전방, X 우측, Y 하방** (표준 Optical Frame) | PC A Isaac Sim | `/camera/rgb`, `/camera/depth`, `/camera/semantic`, `/camera/camera_info`의 `header.frame_id` 고정 |

- **전 구간 좌표 통일 원칙:** ROS 2, WebSocket, REST API, SQLite에 저장·전달되는 **모든 2D/3D 좌표 `(x, y, z)`는 `map`(= Sim World) 좌표계, 단위 미터(`float`, m)** 로 통일합니다.
- **각도(`yaw`) 단위:** 라디안(`float`, rad, 범위 $[-\pi, \pi]$), 반시계 방향 양수(ROS 표준).
- **World ↔ 2D 맵 픽셀 변환:** 프론트엔드 렌더링 레이어에서만 `GET /api/map` 메타데이터를 사용해 변환합니다.
  - $\text{px} = \frac{x - \text{origin\_x}}{\text{resolution}}$
  - $\text{py} = \text{height\_px} - \frac{y - \text{origin\_y}}{\text{resolution}}$
  - *(역변환)* $x = \text{origin\_x} + \text{px} \cdot \text{resolution}$, $y = \text{origin\_y} + (\text{height\_px} - \text{py}) \cdot \text{resolution}$

### 0.3 공통 Enum 및 데이터 타입

모든 계층(Python Pydantic / ROS 2 JSON / TypeScript / SQLite)은 아래 문자열 Enum과 타입을 정확히 일치시킵니다.

| 타입명 | 허용 값 / 구조 | 설명 |
| :--- | :--- | :--- |
| `MissionStatus` | `"RUNNING"` \| `"COMPLETED"` \| `"STOPPED"` \| `"FAILED"` | DB 및 REST 미션 생명주기 상태 |
| `MissionState` | **1차:** `"IDLE"` \| `"PATROL"`<br>**2차:** `"APPROACH"` \| `"EXCAVATE"` \| `"VERIFY"`<br>**3차:** `"SPRAY"` | `mission_manager` 실시간 FSM 상태 |
| `MissionEndReason` | `null` \| `"COMPLETED"` \| `"STOPPED"` \| `"FAILED"` | `IDLE` 복귀 시 종료 사유 (진행 중엔 `null`) |
| `EmberStage` | `"suspect"` \| `"confirmed"` | 1차는 `"confirmed"`만 사용, 2차는 1차 의심(`"suspect"`) → 굴착 후 재검증(`"confirmed"`) |
| `SuppressionStatus` | `"SUPPRESSED"` \| `"MANUAL_REQUIRED"` | 3차 물 분사 진압 결과 (`null` = 미진압/해당 없음) |
| `VisionAlgorithm` | `"opencv"` \| `"yolo"` | 1차 기본값 `"opencv"`, 2차 동적 전환 |
| `MissionCommandType` | `"START"` \| `"STOP"` | `/mission/command` 제어 명령 |
| `Waypoint` | `{ "x": float, "y": float, "yaw": float \| null }` | `yaw`가 `null`이면 로봇 진행 방향 자동 적용 |
| `Timestamp (ISO 8601)` | `string` (UTC, 예: `"2026-12-10T12:34:56.789Z"`) | HTTP / WS / SQLite 공통 타임스탬프 |

### 0.4 QoS 정책 및 `web_video_server` 호환 규약

1. **PC A → PC B 센서 토픽:** 대역폭 보호를 위해 전부 `SensorDataQoS` (`BEST_EFFORT`, `VOLATILE`, `KEEP_LAST(5)`).
2. **PC B 내부 가공·제어 토픽:** `/camera/thermal_fake`, `/ember/detected`, `/mission/*`, `/vision/*`는 **`RELIABLE`** 통일.
3. **`web_video_server`의 `/camera/rgb` QoS 불일치 방지 규약:**
   - `/camera/rgb`는 `BEST_EFFORT`로 수신되므로, `web_video_server`가 기본 `RELIABLE` 구독 시 영상이 나오지 않을 수 있습니다.
   - **표준 대응:** PC B 통합 Launch에서 `web_video_server`가 `BEST_EFFORT` 구독을 지원하도록 설정(또는 쿼리 `&qos_profile=sensor_data`)합니다. 만약 설치된 `web_video_server` 빌드에서 `BEST_EFFORT` 구독이 실패할 경우, PC B에서 `topic_tools relay`로 `/camera/rgb`를 `RELIABLE` QoS의 `/camera/rgb_reliable`로 릴레이하고 프론트엔드 환경변수(`VITE_RGB_STREAM_TOPIC`)만 전환합니다.

---

## 1. GPU PC A (Isaac Sim) ↔ GPU PC B (ROS 2) — Fast DDS

모든 카메라 센서는 **`640×480 @ 10~15Hz`**, `BEST_EFFORT`(SensorDataQoS), `frame_id: "camera_optical_frame"`으로 통일합니다.

### 1.1 인터페이스 요약

| 단계 | 데이터 내용 | 방향 | 방식 | 인터페이스명 | ROS 2 메시지 / 액션 타입 | 주기 | QoS |
| :---: | :--- | :---: | :---: | :--- | :--- | :---: | :---: |
| 1차 | 시뮬레이션 동기화 시간 | A → B | Topic | `/clock` | `rosgraph_msgs/msg/Clock` | Sim Step | `BEST_EFFORT` |
| 1차 | 전방 RGB 영상 | A → B | Topic | `/camera/rgb` | `sensor_msgs/msg/Image` | 10~15Hz | `BEST_EFFORT` |
| 1차 | 전방 Depth(거리) 맵 | A → B | Topic | `/camera/depth` | `sensor_msgs/msg/Image` | 10~15Hz | `BEST_EFFORT` |
| 1차 | 시맨틱 라벨 마스크 (픽셀별 클래스 ID) | A → B | Topic | `/camera/semantic` | `sensor_msgs/msg/Image` | 10~15Hz | `BEST_EFFORT` |
| 1차 | 시맨틱 클래스 ID ↔ 라벨명 매핑 | A → B | Topic | `/camera/semantic_labels` | `std_msgs/msg/String` (JSON) | 10~15Hz (Latch) | `RELIABLE` + `TRANSIENT_LOCAL` *(PC B 구독은 `BEST_EFFORT` 호환)* |
| 1차 | 카메라 내부 파라미터 (초점거리 등) | A → B | Topic | `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | 10~15Hz | `BEST_EFFORT` |
| 1차 | 사방 회피용 Depth 맵 (`front`/`back`/`left`/`right`) | A → B | Topic | `/spot/<name>/depth` | `sensor_msgs/msg/Image` (`32FC1`, `320×240`) | ~10Hz | `BEST_EFFORT` |
| 1차 | 사방 회피용 카메라 내부 파라미터 | A → B | Topic | `/spot/<name>/camera_info` | `sensor_msgs/msg/CameraInfo` | ~10Hz | `BEST_EFFORT` |
| 1차 | 로봇 Ground-Truth 위치·속도 | A → B | Topic | `/odom` | `nav_msgs/msg/Odometry` | 30~50Hz | `BEST_EFFORT` |
| 1차 | 동적/정적 좌표계 변환 트리 | A → B | Topic | `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` | 30~50Hz / Latch | `RELIABLE` (`tf_static`: `TRANSIENT_LOCAL`) |
| 1차 | 로봇 선속도·각속도 주행 명령 | B → A | Topic | `/cmd_vel` | `geometry_msgs/msg/Twist` | 10~20Hz | `RELIABLE` |
| 2차 | 굴착 팔·갈퀴 동작 명령 (접지·고정·복귀·토양 제거) | B → A | Topic | `/excavate/arm_command` | `std_msgs/msg/String` (JSON) | 이벤트 (상태 전이 시) | `RELIABLE` |
| 2차 | 굴착 팔·갈퀴 상태·접촉력 피드백 | A → B | Topic | `/excavate/arm_status` | `std_msgs/msg/String` (JSON) | 20Hz | `RELIABLE` |
| 3차 | 물 분사 노즐 조준·분사 제어 명령 | B → A | Topic | `/spray/command` | `std_msgs/msg/String` (JSON) | 이벤트 | `RELIABLE` |
| 3차 | 물 분사 진행 상태·착탄 결과 피드백 | A → B | Topic | `/spray/status` | `std_msgs/msg/String` (JSON) | 2Hz (0.5s) + 상태 전이 | `RELIABLE` |

### 1.2 센서 인코딩 및 페이로드 상세 규약

- **`/camera/rgb`** (`sensor_msgs/msg/Image`)
  - `encoding`: `"rgb8"` (640×480×3, uint8)
  - `header.frame_id`: `"camera_optical_frame"`
- **`/camera/depth`** (`sensor_msgs/msg/Image`)
  - `encoding`: `"32FC1"` (640×480, float32, 단위: **meter**)
  - 유효 거리 외 픽셀은 `NaN` 또는 `inf`가 포함될 수 있으므로 수신 노드(`hotspot_detector_node`)에서 반드시 `np.isfinite` 및 유효 거리(`vision.yaml` 기본 `[0.60, 3.0]` m, 코드 기본 `[0.15, 15.0]` m) 필터링 수행.
- **`/camera/semantic`** (`sensor_msgs/msg/Image`)
  - `encoding`: `"32SC1"` (640×480, int32 — 픽셀별 시맨틱 클래스 ID)
  - *(주의)* Isaac Sim `ROS2CameraHelper` 출력이 `16UC1`인 경우에도 PC B에서 `cv_bridge`로 `int32` 캐스팅하여 호환하되, 기본 규격은 `32SC1`로 고정.
- **`/camera/semantic_labels`** (`std_msgs/msg/String`, JSON)
  - Isaac Sim 씬 로드 시 생성되는 클래스 ID ↔ 시맨틱 라벨 매핑 사전.
  - **표준 시맨틱 클래스명 규약:**
    - 1차 필수: `"exposed_ember"` (지상 노출 고열 열원), `"tree"`, `"ground"`
    - 2차 추가: `"buried_ember_zone"` (지중 잔불 주변 온도 확산 에셋), `"soil_cover"` (굴착 대상 상부 토양/낙엽)
  ```json
  {
    "0": { "class": "UNLABELLED" },
    "1": { "class": "ground" },
    "2": { "class": "tree" },
    "3": { "class": "exposed_ember" },
    "4": { "class": "buried_ember_zone" },
    "5": { "class": "soil_cover" }
  }
  ```
- **`/spot/<name>/depth`, `/spot/<name>/camera_info`** (`<name>` = `front` | `back` | `left` | `right`)
  - 1차 사방 Depth 기반 국소 회피(`depth_avoid_nav_node`) 전용 추가 토픽 (`320×240`, `32FC1` m, `BEST_EFFORT`, ~10Hz). DDS 대역폭 보호를 위해 320×240 해상도 사용.
- **`/cmd_vel`** (`geometry_msgs/msg/Twist`)
  - 4족 보행 안전 범위(1차 평지 권장): `linear.x` $\in [-0.5, 0.8]$ m/s, `linear.y` $\in [-0.3, 0.3]$ m/s, `angular.z` $\in [-0.8, 0.8]$ rad/s.
  - **[2차] 단일 발행자 규약:** `/cmd_vel` 발행 노드는 `depth_avoid_nav_node`(`/follow_waypoints`·`/navigate_to_pose` 실행 중)와 `excavate_ember_server`(`/excavate_ember` 실행 중) 두 개이며, **어느 시점이든 활성 Goal을 가진 노드 하나만 0이 아닌 명령을 발행**합니다. 대기(Goal 없음) 상태의 노드는 상태 전이 직후 정지 명령(`Twist()`) 1회 외에는 `/cmd_vel`을 주기 발행하지 않습니다. (`depth_avoid_nav_node`는 `publish_zero_when_idle: false` 필요 — 센서 타임아웃 안전 정지는 예외로 허용)

### 1.3 [2차] 커스텀 Action 정의: `ember_interfaces/action/ExcavateEmber.action`

패키지 위치: `ros2_ws/src/ember_interfaces/action/ExcavateEmber.action`

- **배치 구조 (PC B 서버 + PC A 팔 브리지):** `/excavate_ember` Action 서버는 **PC B의 `excavate_ember_server`(`ember_mission/excavate_ember_server_node.py`)** 가 제공합니다. 서버가 굴착 FSM(20Hz)을 구동하며 본체 후진 견인은 `/cmd_vel`로, 팔·갈퀴 동작은 `/excavate/arm_command`로 PC A의 Isaac Sim 팔 브리지(`isaac_sim/spot_arm_excavate_bridge.py`)에 지시하고, `/excavate/arm_status`·`/odom`·`/spot/back/depth`로 안전 조건을 감시합니다. (1.4절 참조)
- **리치 판정:** 서버는 `base_link` 기준 목표점의 전방 거리 `0.22 ~ 0.90 m`, 횡방향 `|y| ≤ 0.35 m`를 벗어나면 `OUT_OF_REACH`로 거절합니다. (`APPROACH` 정지 인정 범위를 포함: 접근 거리 `0.48 m` ± 정밀 정렬 위치 오차 `0.25 m` → 약 `0.23 ~ 0.73 m`이며, 내리막 경사 대응을 위해 하한을 `0.22 m`, 상한을 `0.90 m`로 넓게 설정. `excavate_ember.yaml`의 `reach_min_m`·`reach_max_m`·`lateral_max_m`)

- **기구 및 동작 규약 (Spot Arm 볼트 체결형 갈퀴 · 본체 후진 견인 굴착):**
  - `APPROACH` 완료 시 로봇은 의심 열원 정면 **`0.48 m`(± `0.25 m`, 즉 `0.23 ~ 0.73 m`)** 거리(Spot Arm 갈퀴 유효 리치, 갈퀴 접지점은 목표 너머 `+0.14 m`)에 정지하며, 주행 중 팔은 `Stow` 잠금 상태를 유지합니다.
  - **굴착 시 보행 베이스 ↔ 로봇암 조율 규약:** 팔 단독 토크 한계(~50 N)를 보완하기 위해, `POSITIONING` 단계에서 정지 상태로 팔을 내려 갈퀴를 지면에 접지·고정하고, `DIGGING` 단계에서 팔을 버팀 자세로 유지한 채 **로봇 본체가 저속 후진(`/cmd_vel`, `linear.x < 0`)하며 갈퀴를 끌어 굴착**합니다. `RETRACTING` 단계에서는 본체 정지 후 팔을 들어 올려 `Stow` 자세로 복귀합니다.
  - **`dig_depth_m` 2단계 긁기 규약:** `0.05` = 1차 표층 낙엽·재 얕은 쓸기, `0.15` = 2차 미탐지 시 부엽토(5~10 cm) 깊은 긁기.
  - **장애물 예외 처리 규약:** 고정 장애물(돌·굵은 뿌리) 걸림으로 팔 관절 추종 오차가 임계치를 초과하거나 후진 중 본체 정체가 감지되면 전복 전에 즉시 후진을 중단하고 팔을 복귀시킨 뒤 `success: false`, `message: "OBSTRUCTION: <상세 사유>"`로 반환합니다.
  - *(3차 물 분사 진압 토픽 `/spray/command`, `/spray/status`, `/ember/suppression` 계약은 2.8절 참조)*

```ros2
# Goal: 굴착 목표 지점 (map 프레임 기준)
string mission_id
geometry_msgs/Point target_point    # 의심 열원 World 3D 좌표 (m)
float32 dig_depth_m                 # 목표 굴착 깊이 (0.05: 1차 표층 낙엽 쓸기 | 0.15: 2차 부엽토 깊은 긁기, <=0 시 기본값 0.15)
float32 drag_distance_m             # 본체 후진 견인 거리 (m, <=0 시 서버 기본값 0.50 사용)
float32 timeout_sec                 # 최대 허용 시간 (초, <=0 시 기본값 15.0)
---
# Result: 굴착 완료 결과
bool success                        # 굴착 동작 정상 완료 여부
string error_code                   # "" | "OBSTRUCTION" | "BACK_BLOCKED" | "TIP_RISK" | "OUT_OF_REACH" | "TIMEOUT" | "CANCELED"
string message                      # 상태 요약 또는 상세 실패 사유 (고정 장애물 중단 시 "OBSTRUCTION: ..." 접두사 사용)
float32 elapsed_sec                 # 소요 시간 (초, sim time 기준)
float32 dragged_distance_m          # 실제 후진 견인 거리 (m)
---
# Feedback: 굴착 진행률
string phase                        # "POSITIONING" | "DIGGING" | "RETRACTING"
float32 progress                    # 0.0 ~ 1.0
```

### 1.4 [2차] 굴착 팔 브리지 토픽: `/excavate/arm_command` & `/excavate/arm_status`

`excavate_ember_server`(PC B) ↔ Isaac Sim 팔 브리지(PC A) 간 내부 제어 채널입니다. 두 토픽 모두 `std_msgs/msg/String`(JSON), `RELIABLE`, depth 10.

- **`/excavate/arm_command`** (B → A, FSM 상태 전이 시 1회 발행)

| `cmd` | 추가 필드 | 의미 |
| :--- | :--- | :--- |
| `"POSITION"` | `target_base_xyz: [x, y, z]` (m), `dig_depth_m: float` | 정지 상태에서 팔을 내려 갈퀴를 목표점에 접지·고정 |
| `"HOLD"` | — | 갈퀴 접지 자세 유지 (본체 후진 견인 중) |
| `"RETRACT"` | — | 갈퀴를 들어 올려 `Stow` 자세로 복귀 |
| `"EXPOSE"` | `target_map_xyz: [x, y, z]` (m), `dig_depth_m: float` | 견인 거리 도달 시 노출 진행 알림 (PC A `spot_arm_excavate_bridge`에서는 로그 출력용이며, 실제 낙엽 제거·노출은 `DIGGING` 중 `LitterRake` 물리 쓸기로 자동 수행) |

  - *(좌표계 예외)* `target_base_xyz`는 팔 IK 입력을 위한 **`base_link` 기준**(x 전방, y 좌측, z 상방, m) 좌표로, 0.2절·AGENTS.md "모든 좌표는 `map`" 규약의 유일한 예외입니다. `target_map_xyz`는 `map` 좌표입니다.

```json
{ "cmd": "POSITION", "target_base_xyz": [0.80, 0.00, -0.45], "dig_depth_m": 0.05 }
```

- **`/excavate/arm_status`** (A → B, 20Hz)

| 키 | 타입 | 필수 | 설명 |
| :--- | :--- | :---: | :--- |
| `state` | `string` | O | `"STOWED"` \| `"POSITIONING"` \| `"PLANTED"` \| `"RETRACTING"` \| `"OBSTRUCTED"` |
| `max_joint_error_rad` | `float` | O | 팔 관절 추종 오차 최대값 (rad). 서버는 `arm_error_rad_limit`(기본 `0.25`) 초과 시 `OBSTRUCTION` 중단 *(키네마틱 PC A 브리지는 상수 `0.01`을 발행하고, 실제 걸림·타임아웃은 `state == "OBSTRUCTED"`로 통지)* |
| `contact` | `bool` | X | 갈퀴 지면 접촉 여부 (`state == "PLANTED"`) |
| `force_z_n`, `force_x_n` | `float` | X | 갈퀴 접촉력 수직·견인 방향 성분 (N) |
| `terrain_z_m`, `rake_tip_z_m` | `float` | X | 목표점 지면 높이 및 갈퀴 끝단 높이 (`map`, m) |
| `force_control_active` | `bool` | X | 접촉 센서 기반 힘 제어 사용 여부 |

  - 서버는 `state`·`max_joint_error_rad`만 필수로 사용하며, 선택 필드는 디버깅·튜닝용입니다. `state == "OBSTRUCTED"` 수신 시 즉시 후진 정지 후 `RETRACT`를 지시합니다.

---

## 2. GPU PC B 내부 노드 간 통신 — Fast DDS (로컬)

### 2.1 인터페이스 요약

| 단계 | 데이터 내용 | 방향 | 방식 | 인터페이스명 | ROS 2 타입 | QoS |
| :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| 1차 | `map → odom` 정적 항등 TF | `static_tf` → 주행/비전 | Topic | `/tf_static` | `tf2_msgs/msg/TFMessage` (`0 0 0 0 0 0 map odom`) | `RELIABLE` + `TRANSIENT_LOCAL` |
| 1차 | 사방 Depth 국소 회피 상태·디버그 | `depth_avoid_nav` → RViz/모니터 | Topic | `/avoid/state`, `/avoid/polar` | `std_msgs/msg/String`, `sensor_msgs/msg/LaserScan` | `RELIABLE` (`/avoid/state`: `TRANSIENT_LOCAL`) |
| 1차 | 가상 열화상 영상 (`COLORMAP_INFERNO`) | `thermal_sim` → `detector`, `video` | Topic | `/camera/thermal_fake` | `sensor_msgs/msg/Image` (`bgr8`) | `RELIABLE` |
| 1차 | 탐지 열원 3D 좌표·온도·스냅샷 경로 | `vision_spec_adapter` → `mission`, `bridge` | Topic | `/ember/detected` | `std_msgs/msg/String` (JSON) | `RELIABLE` |
| 1차 | 미션 제어 + 웨이포인트 통합 명령 | `bridge` → `mission` | Topic | `/mission/command` | `std_msgs/msg/String` (JSON) | `RELIABLE` |
| 1차 | 현재 미션 FSM 상태 + 종료 사유 | `mission` → `bridge`, `vision` | Topic | `/mission/state` | `std_msgs/msg/String` (JSON) | `RELIABLE` + `TRANSIENT_LOCAL` |
| 1차 | 다중 웨이포인트 자율주행 실행 | `mission` ↔ `depth_avoid_nav` | Action | `/follow_waypoints` | `nav2_msgs/action/FollowWaypoints` | Action Default |
| 2차 | 의심 지점 전면 정밀 접근 | `mission` ↔ `depth_avoid_nav` | Action | `/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | Action Default |
| 2차 | 지중 잔불 토양 굴착 요청·피드백·완료 | `mission` ↔ `excavate_ember_server` | Action | `/excavate_ember` | `ember_interfaces/action/ExcavateEmber` | Action Default (`RELIABLE`) |
| 2차 | 굴착 전/후·진압 후 스냅샷 촬영 및 재검증 | `mission` ↔ `vision_spec_adapter` | Service | `/vision/capture_verify` | `ember_interfaces/srv/CaptureVerify` | Service Default |
| 2차 | 탐지 알고리즘 런타임 전환 요청 | `bridge` → `vision_spec_adapter` | Topic | `/vision/set_algorithm` | `std_msgs/msg/String` (JSON) | `RELIABLE` |
| 2차 | 탐지 알고리즘 전환 완료 피드백 | `vision_spec_adapter` → `bridge` | Topic | `/vision/algorithm_status` | `std_msgs/msg/String` (JSON) | `RELIABLE` + `TRANSIENT_LOCAL` |
| 3차 | 물 분사 진압 완료/실패 보고 | `mission` → `bridge` | Topic | `/ember/suppression` | `std_msgs/msg/String` (JSON) | `RELIABLE` |

*(참고: 1·2차 모두 Nav2 대신 사방 Depth 기반 국소 회피 노드(`depth_avoid_nav_node`)가 `/follow_waypoints`·`/navigate_to_pose` 액션 서버와 `/cmd_vel`을 직접 제공합니다. `/navigate_to_pose`는 Coarse 회피 주행 후 Fine 3자유도 정밀 정렬(위치 `±0.25 m`, 방향 `±8°`; yaml `fine_pos_tolerance`)로 동작하며, 접근 포즈(의심 지점 정면 `approach_standoff_m`, 기본 `0.48 m`)는 `mission_manager`가 계산해 Goal로 전달합니다. 추후 Nav2로 교체하더라도 Global Costmap `rolling_window: true` 또는 `map_server` `/map`을 추가하며 상위 액션 계약은 동일하게 유지합니다.)*

### 2.2 가상 열화상 및 온도 산출 규약 (`thermal_sim_node` → `hotspot_detector_node`)

- `/camera/thermal_fake`: `encoding: "bgr8"`, `640×480`, `COLORMAP_INFERNO` 적용.
- **가상 온도 매핑 기준 (시뮬레이션 규격):**
  - 배경(`ground`, `tree`, `UNLABELLED`): 18 ~ 28 °C (픽셀 강도 20~50)
  - 2차 1차 의심 구역(`buried_ember_zone`, 가우시안 블러 적용): 55 ~ 95 °C (픽셀 강도 110~170)
  - 노출 고열 열원(`exposed_ember`): 220 ~ 380 °C (픽셀 강도 220~255)
  - `hotspot_detector_node`는 컨투어 내 최대 밝기(또는 semantic 클래스별 매핑 테이블)를 `max_temp_c` (`float`, °C)로 환산해 보고합니다.

### 2.3 토픽 JSON 페이로드 상세 스키마

#### 1) `/ember/detected` (`detector` → `mission`, `bridge`)
- **동작 규약:**
  - `vision_spec_adapter_node`는 `/mission/state`를 구독하여 `state == "PATROL"`일 때만 `/ember/detected` 자동 발행을 허용하며(`require_patrol=True`), `hotspot_detector_node`는 **새로운 `mission_id`로 미션이 시작되면 내부 중복 제거 좌표 캐시(`SuspectRegistry`)를 초기화**합니다.
  - 1차 MVP: 지상 노출 고열 탐지 시 `stage: "confirmed"`로 즉시 발행 (`before_*_path`는 `null`).
  - 2차 고도화: 순찰 중 의심 구역 탐지 시 `stage: "suspect"` 발행 → `mission_manager`가 접근·굴착 후 `/vision/capture_verify` 호출 → 재검증 확정 시 `detector`가 `stage: "confirmed"` (`before_rgb_path`/`before_thermal_path` 및 확정 `rgb_path`/`thermal_path` 포함)로 발행.
  - `rgb_path` / `thermal_path`는 PC B 로컬 임시 디렉터리(`/tmp/fire_digger_snapshots/...`) 절대 경로이며, `api_bridge_node`가 이 파일을 읽어 Backend로 멀티파트 업로드합니다.

```json
{
  "mission_id": "m_20261210_214500_a1b2",
  "stage": "confirmed",
  "x": 12.45,
  "y": -3.20,
  "z": 0.12,
  "max_temp_c": 318.4,
  "confidence": 0.94,
  "algorithm": "opencv",
  "rgb_path": "/tmp/fire_digger_snapshots/m_20261210_214500_a1b2_1765370700_rgb.jpg",
  "thermal_path": "/tmp/fire_digger_snapshots/m_20261210_214500_a1b2_1765370700_thermal.jpg",
  "before_rgb_path": null,
  "before_thermal_path": null,
  "detected_at": "2026-12-10T12:45:00.123Z"
}
```

| 필드 | 타입 | 필수 | 비고 |
| :--- | :--- | :---: | :--- |
| `mission_id` | `string` | O | 현재 진행 중인 미션 ID |
| `stage` | `EmberStage` | O | `"suspect"` (2차 1차탐지) \| `"confirmed"` (1차 탐지 / 2차 굴착 후 확정) |
| `x`, `y`, `z` | `float` | O | `map` 프레임 기준 World 3D 좌표 (m) |
| `max_temp_c` | `float` | O | 추정 최고 온도 (°C) |
| `confidence` | `float` | O | 탐지 신뢰도 (`0.0` ~ `1.0`, OpenCV는 면적/강도 정규화 값) |
| `algorithm` | `VisionAlgorithm` | O | `"opencv"` \| `"yolo"` |
| `rgb_path` | `string` | O | 확정 시점(2차는 굴착 후) RGB 스냅샷 로컬 경로 (`suspect` 시 `null` 허용) |
| `thermal_path` | `string` | O | 확정 시점(2차는 굴착 후) 열화상 스냅샷 로컬 경로 (`suspect` 시 `null` 허용) |
| `before_rgb_path` | `string \| null` | X (2차) | 굴착 전 RGB 스냅샷 로컬 경로 (1차는 `null`) |
| `before_thermal_path` | `string \| null` | X (2차) | 굴착 전 열화상 스냅샷 로컬 경로 (1차는 `null`) |
| `detected_at` | `string` (ISO 8601) | O | 탐지 시각 (UTC) |

#### 2) `/mission/command` (`bridge` → `mission`)
```json
{
  "mission_id": "m_20261210_214500_a1b2",
  "command": "START",
  "waypoints": [
    { "x": 5.0, "y": 2.0, "yaw": null },
    { "x": 12.0, "y": -3.0, "yaw": 1.57 }
  ]
}
```
- `command: "STOP"`일 때 `waypoints`는 빈 배열 `[]`로 전송합니다.

#### 3) `/mission/state` (`mission` → `bridge`, `detector`)
```json
{
  "mission_id": "m_20261210_214500_a1b2",
  "state": "PATROL",
  "reason": null,
  "current_waypoint_index": 1,
  "total_waypoints": 4,
  "updated_at": "2026-12-10T12:45:10.500Z"
}
```
- `state`가 `"IDLE"`로 전이될 때 직전 미션의 종료 사유를 `reason`에 담아 발행합니다 (`"COMPLETED"` | `"STOPPED"` | `"FAILED"`). 초기 부팅 직후 `IDLE`일 때는 `mission_id: null`, `reason: null`.

#### 4) [2차] `/vision/set_algorithm` (`bridge` → `detector`) & `/vision/algorithm_status` (`detector` → `bridge`)
```json
// /vision/set_algorithm
{
  "algorithm": "yolo"
}

// /vision/algorithm_status
{
  "algorithm": "yolo",
  "ready": true,
  "message": "YOLO model loaded successfully"
}
```

### 2.4 [2차] 커스텀 Service 정의: `ember_interfaces/srv/CaptureVerify.srv`

패키지 위치: `ros2_ws/src/ember_interfaces/srv/CaptureVerify.srv`

- **흐름 규약 (역할 분리):**
  - **지상 노출 잔불(`stage: "confirmed"`):** 순찰 중 탐지 시점 스냅샷으로 `detector`가 즉시 `/ember/detected`를 발행하며 이 서비스를 호출하지 않습니다.
  - **지중 잔불(`stage: "suspect"`) 반복 굴착:** `mission_manager`가 `[굴착 포즈(목표 정면 `approach_standoff_m` 0.48 m)에서 EXCAVATE → 같은 굴착 라인의 관측 포즈(목표 정면 1.5 m)로 후퇴 → mode="AFTER_EXCAVATE" 호출]`을 노출 확인 또는 최대 횟수(`max_excavation_attempts`, 기본 3)까지 반복합니다. 1회차는 `dig_depth_m=0.05`, 이후 `0.15`.
  1. *(선택)* `mode="BEFORE_EXCAVATE"`: 굴착 전 스냅샷을 `before_*_path`로 저장. **2·3차 통합에서는 호출하지 않습니다** — 굴착 포즈(`0.48 m`)에서는 목표가 수평 전방 카메라 시야(수직 ±33°) 아래로 벗어나기 때문입니다. 이 경우 `before_*_path`는 `null`입니다.
  2. `mode="AFTER_EXCAVATE"`: `detector`가 노출 고열 재검증 + 굴착 후 스냅샷 저장 → **`verified == true`이면 `detector`가 굴착 후 `rgb_path`/`thermal_path`(및 BEFORE 기록이 있으면 `before_*_path`)를 묶어 `/ember/detected` (`stage: "confirmed"`) 토픽으로 발행**합니다.
  3. 이를 통해 `api_bridge_node`는 1차/2차 구분 없이 `/ember/detected` 구독만으로 Backend 업로드를 일원화합니다.

```ros2
# Request
string mission_id
string mode                         # "BEFORE_EXCAVATE" | "AFTER_EXCAVATE" | "AFTER_SUPPRESS"
geometry_msgs/Point suspect_point   # 1차 의심 지점 World 좌표 (m)
---
# Response
bool success                        # 서비스 실행 성공 여부
bool verified                       # AFTER_EXCAVATE: 노출 확정 / AFTER_SUPPRESS: 진압 확인 (BEFORE 시 false)
float32 max_temp_c                  # 측정 최고 온도 (°C)
string rgb_path                     # 촬영된 RGB 스냅샷 로컬 경로
string thermal_path                 # 촬영된 열화상 스냅샷 로컬 경로
string message                      # 상세 로그 또는 실패 사유
```

---

### 2.8 [3차] 물 분사 진압: `/spray/command` · `/spray/status` · `/ember/suppression`

모두 `std_msgs/msg/String`(JSON), `RELIABLE`. `/spray/*`는 PC B `mission_manager` ↔ PC A 굴착 브리지, `/ember/suppression`은 `mission_manager` → `api_bridge_node`.

```json
// /spray/command   (cmd: "START" | "STOP")
{"cmd": "START", "request_id": "m_1-1700000000000", "target_map_xyz": [2.1, -3.4, 0.1], "duration_s": 6.0}
// /spray/status    (state: "AIMING" | "SPRAYING" | "STOWING" | "DONE" | "FAILED", 0.5초마다 반복)
{"request_id": "m_1-1700000000000", "state": "DONE", "target_map_xyz": [2.1, -3.4, 0.1], "miss_m": 0.012, "message": "분사 완료"}
// /ember/suppression (status: "SUPPRESSED" | "MANUAL_REQUIRED")
{"mission_id": "m_1", "status": "SUPPRESSED", "x": 2.1, "y": -3.4, "z": 0.1, "attempts": 1, "max_temp_c": 24.8,
 "rgb_path": "/tmp/fire_digger_snapshots/..jpg", "thermal_path": "/tmp/fire_digger_snapshots/..jpg", "message": "...", "updated_at": "2026-12-17T00:00:00.000Z"}
```

- **흐름:** 굴착 후 노출 확정 → `SPRAY` → `state=DONE`이면 `VERIFY`에서 `capture_verify(AFTER_SUPPRESS)` → 실패 시 관측 포즈 재정렬 후 1회 더(`max_spray_attempts` 2) → 그래도 실패하면 `MANUAL_REQUIRED`.
- **`FAILED` 사유 접두사:** `AIM_FAILED`, `MISSED`, `OUT_OF_RANGE`(수평 2.5 m 초과), `ARM_BUSY`, `BUSY`, `BAD_TARGET`, `UNAVAILABLE`, `CANCELED`.
- **재분사 전 위치 재측정(PC B):** 첫 분사로 꺼지지 않으면 `mission_manager`가 `/hotspot/detections`(`stamp`, `detections[].p_map`·`peak_c`)를 2초간 모아 처음 좌표 0.5 m 안의 100 °C 이상 열원 위치를 다시 구해 그 좌표로 분사합니다. `/ember/suppression`의 좌표는 처음 열원 좌표를 유지합니다. 이 내부 토픽의 해당 필드를 바꿀 때는 미션 담당과 합의합니다.
- **착탄 판정(PC A):** 물줄기가 실제로 닿은 점이 잔불 원판(반경 7.5 cm) 안에 1초 이상 머물면 원판을 숨기고 연기 방출구를 끕니다. `/spray/status`의 optional `extinguished`(`[[x,y,z],...]`, 잔불 실제 위치)에 담고, 하나도 못 맞히면 `FAILED` `MISSED`. 장면에 잔불 원판이 없으면 필드를 생략하고 조준 오차로 판정합니다.
- **열화상 반영:** `thermal_sim_node`는 `extinguished` 지점(필드가 없으면 `DONE`의 목표 좌표) 반경 0.5 m의 열을 끕니다(노드 재기동 시 초기화). 진압 기준은 `suppressed_max_temp_c`(100 °C) 미만.
- **REST:** `POST /api/embers/suppression` (`multipart/form-data`: `mission_id`, `status`, `x`, `y`, `z`, `attempts`, `max_temp_c?`, `updated_at?`, `rgb_file?`, `thermal_file?`). 0.8 m 안의 `confirmed` 열원을 갱신하고 `200` + Ember 객체, 없으면 `404`.
- **WS(`/ws/client`):** `ember_suppression` — payload는 Ember 객체.
- **Ember 추가 필드(모두 nullable):** `suppression_status`, `suppression_attempts`, `suppressed_rgb_url`, `suppressed_thermal_url`, `suppressed_temp_c`, `suppressed_at`. DB `embers`에 같은 이름의 컬럼을 추가합니다(`REAL`: `suppressed_temp_c`, `INTEGER`: `suppression_attempts`, 나머지 `TEXT`). 스냅샷 파일명은 `{mission_id}_{ember_id}_suppressed_{rgb|thermal}.jpg`.

---

## 3. GPU PC B → 개인 PC (Frontend) — HTTP MJPEG

| 단계 | 데이터 내용 | 방향 | 방식 | URL | 비고 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 1차 | 실시간 RGB 영상 스트림 | PC B → Front | HTTP GET | `http://<PC_B_IP>:8080/stream?topic=/camera/rgb&type=mjpeg&quality=70` | 0.4절 QoS 규약 준수 |
| 1차 | 실시간 가상 열화상 스트림 | PC B → Front | HTTP GET | `http://<PC_B_IP>:8080/stream?topic=/camera/thermal_fake&type=mjpeg&quality=80` | `RELIABLE` 토픽 직접 구독 |

- **프론트엔드 구현 규약:** `<img src={...} />` 태그로 직접 바인딩하며, 스트림 끊김(`onError`) 시 3초 간격 자동 재연결(cache-busting 쿼리 추가) 및 "영상 신호 대기 중" 플레이스홀더를 표시합니다.

---

## 4. GPU PC B (`api_bridge_node`) ↔ 개인 PC (FastAPI Backend)

### 4.1 인터페이스 요약

| 단계 | 데이터 내용 | 방향 | 방식 | 엔드포인트 / 이벤트 `type` |
| :---: | :--- | :---: | :---: | :--- |
| 1차 | ROS 브리지 생존 확인 (Heartbeat, 2초 주기) | PC B → Back | WS | `ws://<WEB_IP>:8000/ws/ros` (`heartbeat`) |
| 1차 | 로봇 실시간 위치 $(x, y, \text{yaw})$ (5~10Hz) | PC B → Back | WS | `ws://<WEB_IP>:8000/ws/ros` (`robot_pose`) |
| 1차 | 미션 FSM 상태 변경 + 종료 사유 | PC B → Back | WS | `ws://<WEB_IP>:8000/ws/ros` (`mission_state`) |
| 1차 | 확정 웨이포인트 배열 및 순찰 시작 명령 | Back → PC B | WS | `ws://<WEB_IP>:8000/ws/ros` (`mission_start`) |
| 1차 | 긴급 정지 / 미션 취소 명령 | Back → PC B | WS | `ws://<WEB_IP>:8000/ws/ros` (`mission_stop`) |
| 1차 | 확정 열원 3D 좌표·온도 + 스냅샷 파일 업로드 | PC B → Back | REST | `POST /api/embers` (`multipart/form-data`) |
| 2차 | 1차 지중 잔불 의심 지점 임시 마커 알림 | PC B → Back | WS | `ws://<WEB_IP>:8000/ws/ros` (`suspect_detected`) |
| 2차 | 탐지 알고리즘 전환 명령 (`opencv`/`yolo`) | Back → PC B | WS | `ws://<WEB_IP>:8000/ws/ros` (`set_algorithm`) |
| 2차 | 탐지 알고리즘 전환 완료 알림 | PC B → Back | WS | `ws://<WEB_IP>:8000/ws/ros` (`algorithm_changed`) |
| 3차 | 물 분사 진압 결과 + 진압 후 스냅샷 업로드 | PC B → Back | REST | `POST /api/embers/suppression` (`multipart/form-data`, 2.8절) |

### 4.2 WebSocket 공통 Envelope (`ws://<WEB_IP>:8000/ws/ros`)

모든 WS 메시지는 아래 Envelope 구조를 따릅니다.

```json
{
  "type": "<event_type>",
  "timestamp": "2026-12-10T12:45:00.123Z",
  "payload": { ... }
}
```

- **연결 상태 관리:** Backend는 `/ws/ros` 연결 시 `ros_connected = true`, 연결 해제 또는 6초 이상 `heartbeat` 미수신 시 `ros_connected = false`로 갱신하고 즉시 `/ws/client`로 `ros_status` 이벤트를 브로드캐스트합니다.

#### PC B → Backend 이벤트 `payload`

1. **`heartbeat`** (2초 주기)
   ```json
   { "node": "api_bridge_node", "sim_time_sec": 142.35 }
   ```
2. **`robot_pose`** (5~10Hz 다운샘플링)
   ```json
   { "x": 4.12, "y": 1.85, "yaw": 0.42 }
   ```
3. **`mission_state`** (상태 변경 시 즉시)
   ```json
   {
     "mission_id": "m_20261210_214500_a1b2",
     "state": "IDLE",
     "reason": "COMPLETED",
     "current_waypoint_index": 4,
     "total_waypoints": 4
   }
   ```
   - Backend는 `state == "IDLE"`이고 `reason`이 `"COMPLETED"` / `"STOPPED"` / `"FAILED"`이면 DB `missions.status`와 `ended_at`을 갱신합니다.
4. **`suspect_detected`** *(2차, `stage == "suspect"` 수신 시)*
   ```json
   {
     "mission_id": "m_20261210_214500_a1b2",
     "x": 12.45,
     "y": -3.20,
     "z": 0.12,
     "max_temp_c": 78.5,
     "confidence": 0.81
   }
   ```
5. **`algorithm_changed`** *(2차)*
   ```json
   { "algorithm": "yolo", "ready": true, "message": "YOLO model loaded" }
   ```

#### Backend → PC B 이벤트 `payload`

1. **`mission_start`**
   ```json
   {
     "mission_id": "m_20261210_214500_a1b2",
     "waypoints": [
       { "x": 5.0, "y": 2.0, "yaw": null },
       { "x": 12.0, "y": -3.0, "yaw": 1.57 }
     ]
   }
   ```
2. **`mission_stop`**
   ```json
   { "mission_id": "m_20261210_214500_a1b2" }
   ```
3. **`set_algorithm`** *(2차)*
   ```json
   { "algorithm": "yolo" }
   ```

### 4.3 REST 업로드: `POST /api/embers` (`multipart/form-data`)

`api_bridge_node`가 `/ember/detected` (`stage == "confirmed"` 또는 `"suspect"`)를 수신하면 메타데이터와 로컬 JPEG 파일(있는 경우)을 읽어 아래 폼 필드로 업로드합니다. (`suspect`는 재발화 방지용 사후 재확인 기록을 위해 DB에 `stage="suspect"`로 저장되며, 이후 같은 지점 반경 `0.8 m` 이내에서 `confirmed`가 업로드되면 기존 레코드를 `confirmed`로 승격합니다.)

| 필드명 | 타입 | 필수 | 설명 |
| :--- | :--- | :---: | :--- |
| `mission_id` | `string` (Form) | O | 소속 미션 ID |
| `x`, `y`, `z` | `float` (Form) | O | World 3D 좌표 (m) |
| `max_temp_c` | `float` (Form) | O | 추정 최고 온도 (°C) |
| `stage` | `EmberStage` (Form) | X | `"confirmed"` \| `"suspect"` (기본값 `"confirmed"`, 하위 호환) |
| `confidence` | `float` (Form) | X | 탐지 신뢰도 (기본값 `1.0`) |
| `algorithm` | `VisionAlgorithm` (Form) | X | `"opencv"` \| `"yolo"` (기본값 `"opencv"`) |
| `detected_at` | `string` (Form, ISO 8601) | X | 미전달 시 서버 시각 사용 |
| `rgb_file` | `UploadFile` (`image/jpeg`) | `confirmed` 시 O<br>`suspect` 시 X | 탐지/확정 시점(2차는 굴착 후) RGB 이미지 |
| `thermal_file` | `UploadFile` (`image/jpeg`) | `confirmed` 시 O<br>`suspect` 시 X | 탐지/확정 시점(2차는 굴착 후) 열화상 이미지 |
| `before_rgb_file` | `UploadFile` (`image/jpeg`) | X (2차) | 굴착 전 RGB 이미지 |
| `before_thermal_file` | `UploadFile` (`image/jpeg`) | X (2차) | 굴착 전 열화상 이미지 |

- **성공 응답 (`201 Created`):** Backend는 DB + 로컬 파일 저장(또는 기존 `suspect` 승격) 완료 후 아래 객체를 반환하고, `/ws/client`에 `stage == "confirmed"`이면 `ember_confirmed`, `stage == "suspect"`이면 `ember_recorded`를 브로드캐스트합니다.
  ```json
  {
    "id": 7,
    "mission_id": "m_20261210_214500_a1b2",
    "stage": "confirmed",
    "x": 12.45,
    "y": -3.20,
    "z": 0.12,
    "max_temp_c": 318.4,
    "confidence": 0.94,
    "algorithm": "opencv",
    "rgb_url": "/static/snapshots/m_20261210_214500_a1b2_7_rgb.jpg",
    "thermal_url": "/static/snapshots/m_20261210_214500_a1b2_7_thermal.jpg",
    "before_rgb_url": null,
    "before_thermal_url": null,
    "detected_at": "2026-12-10T12:45:00.123Z",
    "suppression_status": null,
    "suppression_attempts": null,
    "suppressed_rgb_url": null,
    "suppressed_thermal_url": null,
    "suppressed_temp_c": null,
    "suppressed_at": null
  }
  ```
- **에러 응답:** `404 Not Found` (존재하지 않는 `mission_id`), `422 Unprocessable Entity` (필드 누락/타입 오류).

---

## 5. 개인 PC 내부 (Frontend ↔ FastAPI Backend)

### 5.1 인터페이스 요약

| 단계 | 데이터 내용 | 방향 | 방식 | 엔드포인트 / 이벤트 |
| :---: | :--- | :---: | :---: | :--- |
| 1차 | 새로고침 시 초기 시스템 상태 동기화 | Front → Back | REST | `GET /api/system/status` |
| 1차 | 2D 탑뷰 맵 이미지 및 World↔픽셀 변환 메타 조회 | Front → Back | REST | `GET /api/map` |
| 1차 | 미션 생성 및 순찰 시작 | Front → Back | REST | `POST /api/missions` |
| 1차 | 진행 중인 미션 중지 요청 | Front → Back | REST | `POST /api/missions/{mission_id}/stop` |
| 1차 | 과거 미션 목록 및 상태 조회 | Front → Back | REST | `GET /api/missions` |
| 1차 | 특정 미션의 열원(확정·의심) 목록 조회 | Front → Back | REST | `GET /api/missions/{mission_id}/embers` |
| 1차 | 저장된 스냅샷 이미지 파일 조회 | Front → Back | REST | `GET /static/snapshots/{filename}` |
| 1차 | 실시간 상태·위치·마커·ROS 연결 여부 푸시 | Back → Front | WS | `ws://<WEB_IP>:8000/ws/client` (`ros_status`, `robot_pose`, `mission_state`, `ember_confirmed`) |
| 2차 | 다중 지점 TSP 최단 순회 경로 계산 | Front → Back | REST | `POST /api/path/optimize-tsp` |
| 2차 | 드래그 구역 ㄹ자(Boustrophedon) 경로 생성 | Front → Back | REST | `POST /api/path/generate-coverage` |
| 2차 | 탐지 알고리즘 전환 요청 (`opencv`/`yolo`) | Front → Back | REST | `POST /api/vision/algorithm` |
| 2차 확장 | 동적 탑뷰 맵 이미지·메타 업로드 | PC A / Front → Back | REST | `POST /api/map` (`multipart/form-data`) |
| 2차 확장 | 방문 완료 구역 좌표 조회 / 초기화 | Front → Back | REST | `GET /api/path/visited`, `DELETE /api/path/visited` |
| 2차 확장 | 전체 미션·열원 DB 초기화 | Front → Back | REST | `DELETE /api/missions` |
| 2차/3차 | 의심·기록·진압·알고리즘·맵·DB 초기화 푸시 | Back → Front | WS | `ws://<WEB_IP>:8000/ws/client` (`suspect_detected`, `ember_recorded`, `ember_suppression`, `algorithm_changed`, `map_updated`, `visited_cleared`, `db_reset`) |

### 5.2 REST API 상세 스키마

공통 에러 응답 포맷: `{ "detail": "에러 사유 메시지" }`

#### 1) `GET /api/system/status` (1차)
- **Response (`200 OK`):**
  ```json
  {
    "ros_connected": true,
    "active_mission_id": "m_20261210_214500_a1b2",
    "fsm_state": "PATROL",
    "current_waypoint_index": 1,
    "algorithm": "opencv",
    "algorithm_ready": true,
    "robot_pose": { "x": 4.12, "y": 1.85, "yaw": 0.42 },
    "active_waypoints": [
      { "x": 5.0, "y": 2.0, "yaw": null }
    ]
  }
  ```

#### 2) `GET /api/map` (1차)
- **Response (`200 OK`):**
  ```json
  {
    "image_url": "/static/maps/topview_map.png",
    "width_px": 1000,
    "height_px": 1000,
    "resolution": 0.05,
    "origin_x": -25.0,
    "origin_y": -25.0
  }
  ```
  - `origin_x`, `origin_y`: 이미지 **좌하단(bottom-left)** 픽셀의 Sim World 좌표 (m). `resolution`: 1픽셀당 미터(m/px).

#### 3) `POST /api/missions` (1차)
- **Request Body:**
  ```json
  {
    "waypoints": [
      { "x": 5.0, "y": 2.0, "yaw": null },
      { "x": 12.0, "y": -3.0, "yaw": 1.57 }
    ]
  }
  ```
- **Response (`201 Created`):**
  ```json
  {
    "id": "m_20261210_214500_a1b2",
    "status": "RUNNING",
    "waypoints": [
      { "x": 5.0, "y": 2.0, "yaw": null },
      { "x": 12.0, "y": -3.0, "yaw": 1.57 }
    ],
    "created_at": "2026-12-10T12:45:00.000Z",
    "ended_at": null
  }
  ```
- **에러:**
  - `400 Bad Request`: `waypoints`가 비어 있음.
  - `409 Conflict`: 이미 `RUNNING` 상태인 미션이 존재함.
  - `503 Service Unavailable`: `ros_connected == false` (PC B 브리지 미연결).

#### 4) `POST /api/missions/{mission_id}/stop` (1차)
- **Response (`200 OK`):** `{ "mission_id": "m_20261210_214500_a1b2", "requested": true }`
- **에러:** `404 Not Found` (미션 없음), `409 Conflict` (이미 종료된 미션), `503 Service Unavailable` (ROS 미연결).

#### 5) `GET /api/missions` (1차)
- **Query Params (선택):** `?limit=20&offset=0`
- **Response (`200 OK`):** 최신순(`created_at DESC`) 배열.
  ```json
  {
    "missions": [
      {
        "id": "m_20261210_214500_a1b2",
        "status": "COMPLETED",
        "waypoints": [ { "x": 5.0, "y": 2.0, "yaw": null } ],
        "ember_count": 3,
        "created_at": "2026-12-10T12:45:00.000Z",
        "ended_at": "2026-12-10T12:49:12.000Z"
      }
    ]
  }
  ```

#### 6) `GET /api/missions/{mission_id}/embers` (1차)
- **Response (`200 OK`):** `4.3`의 열원 객체 배열 `{ "embers": [ ... ] }`.

#### 7) [2차] `POST /api/path/optimize-tsp`
- **Request Body:** (World m 좌표)
  ```json
  {
    "start": { "x": 0.0, "y": 0.0 },
    "points": [
      { "x": 10.0, "y": 5.0 },
      { "x": 3.0, "y": -4.0 },
      { "x": 8.0, "y": -2.0 }
    ],
    "return_to_start": false
  }
  ```
- **Response (`200 OK`):**
  ```json
  {
    "waypoints": [
      { "x": 3.0, "y": -4.0, "yaw": null },
      { "x": 8.0, "y": -2.0, "yaw": null },
      { "x": 10.0, "y": 5.0, "yaw": null }
    ],
    "total_distance_m": 18.42
  }
  ```

#### 8) [2차] `POST /api/path/generate-coverage`
- **Request Body:** (드래그 사각형 영역, World m 좌표)
  ```json
  {
    "min_x": 2.0,
    "min_y": -5.0,
    "max_x": 12.0,
    "max_y": 5.0,
    "lane_spacing_m": 2.0,
    "start": { "x": 0.0, "y": 0.0 },
    "exclude_visited": false,
    "visited_radius_m": null
  }
  ```
  - *(선택 필드)* `exclude_visited: true` 지정 시 주행 중 누적된 기탐색 구역(반경 `visited_radius_m`, 미지정 시 `max(0.5, lane_spacing_m * 0.55)`)을 제외한 미탐색 ㄹ자 구간만 생성합니다.
  - 누적 기탐색 좌표는 `GET /api/path/visited`로 조회하고 `DELETE /api/path/visited`로 초기화합니다.
- **Response (`200 OK`):**
  ```json
  {
    "waypoints": [
      { "x": 2.0, "y": -5.0, "yaw": null },
      { "x": 12.0, "y": -5.0, "yaw": null },
      { "x": 12.0, "y": -3.0, "yaw": null },
      { "x": 2.0, "y": -3.0, "yaw": null }
    ],
    "total_distance_m": 62.0
  }
  ```

#### 9) [2차] `POST /api/vision/algorithm`
- **Request Body:** `{ "algorithm": "yolo" }`
- **Response (`202 Accepted`):** `{ "algorithm": "yolo", "status": "PENDING" }` *(실제 전환 완료는 WS `algorithm_changed`로 푸시)*
- **에러:** `503 Service Unavailable` (ROS 미연결).

#### 10) [2차 확장] `POST /api/map`
- **Content-Type:** `multipart/form-data` (`image_file`, `width_px`, `height_px`, `resolution`, `origin_x`, `origin_y`)
- **동작:** PNG 형식·크기 검증(`400`/`422`) 후 버전 파일명 `static/maps/topview_map_<ms>_<4hex>.png`와 `map_meta.json`을 저장하고 `/ws/client`로 `map_updated` 브로드캐스트.
- **Response (`200 OK`):** 갱신된 `MapMeta` (`image_url: "/static/maps/topview_map_<ms>_<4hex>.png"`).

#### 11) [2차 확장] `GET /api/path/visited` · `DELETE /api/path/visited` · `DELETE /api/missions`
- **`GET /api/path/visited`:** 현재까지 누적된 방문 구역 좌표 목록 `{ "points": [{ "x", "y" }, ...] }` 반환.
- **`DELETE /api/path/visited`:** 방문 구역 이력을 초기화하고 `/ws/client`로 `visited_cleared` 브로드캐스트.
- **`DELETE /api/missions`:** 전체 미션·열원 DB 및 로컬 스냅샷을 삭제하고 `{ "deleted_missions", "deleted_embers", "deleted_snapshots" }` 반환 및 `db_reset` 브로드캐스트 (`RUNNING` 미션이 있으면 `409 Conflict`).

### 5.3 WebSocket 푸시 (`ws://<WEB_IP>:8000/ws/client`)

`4.2`와 동일한 `{ "type", "timestamp", "payload" }` Envelope 사용.

| 단계 | `type` | `payload` 구조 |
| :---: | :--- | :--- |
| 1차 | `ros_status` | `{ "ros_connected": bool }` |
| 1차 | `robot_pose` | `{ "x": float, "y": float, "yaw": float }` |
| 1차 | `mission_state` | `{ "mission_id": string \| null, "state": MissionState, "reason": MissionEndReason, "current_waypoint_index": int, "total_waypoints": int }` |
| 1차 | `ember_confirmed` | `4.3` `POST /api/embers` 응답 객체와 동일 (`Ember`, 3차 진압 필드 6개 포함) |
| 2차 | `suspect_detected` | `{ "mission_id": string, "x": float, "y": float, "z": float, "max_temp_c": float, "confidence": float }` |
| 2차 확장 | `ember_recorded` | `4.3` `POST /api/embers` 응답 객체 (`stage == "suspect"` DB 저장 시 푸시, 재발화 방지용 사후 확인 마커/로그 반영) |
| 3차 | `ember_suppression` | `POST /api/embers/suppression` 응답 객체 (`Ember`, 진압 상태·횟수·온도·스냅샷 URL 갱신 반영) |
| 2차 | `algorithm_changed` | `{ "algorithm": VisionAlgorithm, "ready": bool, "message": string }` |
| 2차 확장 | `map_updated` | `MapMeta` (`image_url`, `width_px`, `height_px`, `resolution`, `origin_x`, `origin_y`) |
| 2차 확장 | `visited_cleared` | `{ "cleared": true }` |
| 2차 확장 | `db_reset` | `DELETE /api/missions` 응답 요약 객체 (`deleted_missions`, `deleted_embers`, `deleted_snapshots`) |

- *(2차 UI 규약)* 프론트엔드는 `ember_confirmed` 수신 또는 `mission_state`가 `"PATROL"` / `"IDLE"`로 복귀 시 현재 표시 중인 임시 의심 마커(`suspect_detected`)를 해제합니다.

---

## 6. 개인 PC 내부 (FastAPI Backend ↔ DB & Storage)

### 6.1 SQLite 스키마 (DDL)

DB 파일 경로: `web/backend/data/fire_digger.db`

```sql
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS missions (
    id              TEXT PRIMARY KEY,               -- 예: m_20261210_214500_a1b2
    status          TEXT NOT NULL CHECK (status IN ('RUNNING', 'COMPLETED', 'STOPPED', 'FAILED')),
    waypoints_json  TEXT NOT NULL,                  -- JSON 문자열: Waypoint[]
    created_at      TEXT NOT NULL,                  -- ISO 8601 UTC
    ended_at        TEXT                            -- ISO 8601 UTC (진행 중 NULL)
);

CREATE TABLE IF NOT EXISTS embers (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id          TEXT NOT NULL,
    stage               TEXT NOT NULL DEFAULT 'confirmed' CHECK (stage IN ('suspect', 'confirmed')),
    x                   REAL NOT NULL,              -- World X (m)
    y                   REAL NOT NULL,              -- World Y (m)
    z                   REAL NOT NULL,              -- World Z (m)
    max_temp_c          REAL NOT NULL,              -- 추정 최고 온도 (°C)
    confidence          REAL NOT NULL DEFAULT 1.0,  -- 탐지 신뢰도 (0.0 ~ 1.0)
    algorithm           TEXT NOT NULL DEFAULT 'opencv' CHECK (algorithm IN ('opencv', 'yolo')),
    rgb_url             TEXT NOT NULL DEFAULT '',   -- /static/snapshots/..._rgb.jpg (스냅샷 없는 suspect는 '')
    thermal_url         TEXT NOT NULL DEFAULT '',   -- /static/snapshots/..._thermal.jpg (스냅샷 없는 suspect는 '')
    before_rgb_url          TEXT,                   -- [2차] 굴착 전 RGB (1차 NULL)
    before_thermal_url      TEXT,                   -- [2차] 굴착 전 열화상 (1차 NULL)
    detected_at             TEXT NOT NULL,          -- ISO 8601 UTC
    suppression_status      TEXT,                   -- [3차] 'SUPPRESSED' | 'MANUAL_REQUIRED' (NULL = 미진압)
    suppression_attempts    INTEGER,                -- [3차] 물 분사 시도 횟수
    suppressed_rgb_url      TEXT,                   -- [3차] 진압 후 RGB 스냅샷 URL
    suppressed_thermal_url  TEXT,                   -- [3차] 진압 후 열화상 스냅샷 URL
    suppressed_temp_c       REAL,                   -- [3차] 진압 후 측정 최고 온도 (°C)
    suppressed_at           TEXT,                   -- [3차] 진압 보고 시각 (ISO 8601 UTC)
    FOREIGN KEY (mission_id) REFERENCES missions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_embers_mission_id ON embers(mission_id);
CREATE INDEX IF NOT EXISTS idx_missions_created_at ON missions(created_at DESC);
```

### 6.2 로컬 파일 저장소 규약

- **스냅샷 저장 디렉터리:** `web/backend/static/snapshots/`
- **정적 맵 디렉터리:** `web/backend/static/maps/` (`topview_map_<ms>_<4hex>.png` 버전 파일 및 `map_meta.json` — PC A `run_standalone*.py` / `export_topview_map.py` 기동 시 `POST /api/map`으로 자동 업로드)
- **파일명 규칙:** `{mission_id}_{ember_id}_{type}.jpg`
  - `type` 값: `rgb` | `thermal` | *(2차)* `before_rgb` | `before_thermal` | *(3차)* `suppressed_rgb` | `suppressed_thermal`
- **FastAPI 정적 마운트:** `app.mount("/static", StaticFiles(directory="static"), name="static")`

---

## 7. TypeScript 공유 타입 레퍼런스 (`web/frontend/src/types/api.ts`)

```ts
export type MissionStatus = "RUNNING" | "COMPLETED" | "STOPPED" | "FAILED";
export type MissionState = "IDLE" | "PATROL" | "APPROACH" | "EXCAVATE" | "VERIFY" | "SPRAY";
export type MissionEndReason = "COMPLETED" | "STOPPED" | "FAILED" | null;
export type VisionAlgorithm = "opencv" | "yolo";
export type EmberStage = "suspect" | "confirmed";
export type SuppressionStatus = "SUPPRESSED" | "MANUAL_REQUIRED";

export interface Waypoint {
  x: number;
  y: number;
  yaw: number | null;
}

export interface RobotPose {
  x: number;
  y: number;
  yaw: number;
}

export interface MapMeta {
  image_url: string;
  width_px: number;
  height_px: number;
  resolution: number;
  origin_x: number;
  origin_y: number;
}

export interface Mission {
  id: string;
  status: MissionStatus;
  waypoints: Waypoint[];
  ember_count?: number;
  created_at: string;
  ended_at: string | null;
}

export interface Ember {
  id: number;
  mission_id: string;
  stage?: EmberStage;
  x: number;
  y: number;
  z: number;
  max_temp_c: number;
  confidence: number;
  algorithm: VisionAlgorithm;
  rgb_url: string;
  thermal_url: string;
  before_rgb_url: string | null;
  before_thermal_url: string | null;
  detected_at: string;
  suppression_status?: SuppressionStatus | null;
  suppression_attempts?: number | null;
  suppressed_rgb_url?: string | null;
  suppressed_thermal_url?: string | null;
  suppressed_temp_c?: number | null;
  suppressed_at?: string | null;
}

export interface DatabaseResetResponse {
  deleted_missions: number;
  deleted_embers: number;
  deleted_snapshots: number;
}

export interface SystemStatus {
  ros_connected: boolean;
  active_mission_id: string | null;
  fsm_state: MissionState;
  current_waypoint_index: number;
  algorithm: VisionAlgorithm;
  algorithm_ready: boolean;
  robot_pose: RobotPose | null;
  active_waypoints: Waypoint[];
}

export type ClientWsMessage =
  | { type: "ros_status"; timestamp: string; payload: { ros_connected: boolean } }
  | { type: "robot_pose"; timestamp: string; payload: RobotPose }
  | {
      type: "mission_state";
      timestamp: string;
      payload: {
        mission_id: string | null;
        state: MissionState;
        reason: MissionEndReason;
        current_waypoint_index: number;
        total_waypoints: number;
      };
    }
  | { type: "ember_confirmed"; timestamp: string; payload: Ember }
  | { type: "ember_recorded"; timestamp: string; payload: Ember }
  | { type: "ember_suppression"; timestamp: string; payload: Ember }
  | {
      type: "suspect_detected";
      timestamp: string;
      payload: {
        mission_id: string;
        x: number;
        y: number;
        z: number;
        max_temp_c: number;
        confidence: number;
      };
    }
  | {
      type: "algorithm_changed";
      timestamp: string;
      payload: { algorithm: VisionAlgorithm; ready: boolean; message: string };
    }
  | { type: "map_updated"; timestamp: string; payload: MapMeta }
  | { type: "visited_cleared"; timestamp: string; payload: { cleared: boolean } }
  | { type: "db_reset"; timestamp: string; payload: DatabaseResetResponse };
```

---

## 8. 담당자별 인터페이스 준수 체크리스트 (Day 1 검증 기준)

- **[A] 시뮬레이션 (`isaac_sim/`):**
  - `/camera/rgb`(`rgb8`), `/camera/depth`(`32FC1`, m), `/camera/semantic`(`32SC1`), `/camera/camera_info` 모두 `frame_id: "camera_optical_frame"`, `640×480 @ 10~15Hz`, `BEST_EFFORT` 확인
  - `/camera/semantic_labels` JSON 발행 및 `"exposed_ember"` 라벨 포함 확인
  - `topview_map.png` + `origin_x`, `origin_y`, `resolution` 메타값 D에게 전달
  - *(2차)* 팔 브리지가 `/excavate/arm_command` 구독·`/excavate/arm_status` 20Hz 발행(1.4절) 및 `DIGGING` 중 `LitterRake` 물리 쓸기·`EXPOSE` 로그 확인
  - *(3차)* 팔 브리지(`SprayController`)가 `/spray/command` 구독·`/spray/status` 2Hz 발행(2.8절) 및 착탄 시 잔불·연기 소멸 확인
  - *(2차)* 2차 맵 `/camera/semantic_labels`에 `"buried_ember_zone"`, `"soil_cover"` 라벨 포함 확인
- **[B] 비전 (`ember_vision/`):**
  - `/camera/thermal_fake`를 `RELIABLE` + `bgr8`로 발행하고 `web_video_server`에서 `/camera/rgb`와 함께 정상 송출 확인
  - `/mission/state` 구독해 신규 `mission_id` 진입 시 중복 제거 캐시 초기화 확인
  - `/ember/detected` JSON에 `max_temp_c`, `confidence`, `algorithm`, 로컬 스냅샷 경로 모두 포함 확인
- **[C] 주행·미션 (`ember_navigation/`, `ember_mission/`):**
  - `static_transform_publisher`로 `0 0 0 0 0 0 map odom` 발행 및 전 노드 `use_sim_time:=true` 적용 확인
  - `/mission/command` (`START`/`STOP`) 수신 → `/follow_waypoints` 실행 → 완료/취소/실패 시 `/mission/state`에 `reason` 포함해 `IDLE` 발행 확인
  - *(2차)* `/navigate_to_pose` 정밀 접근 → `/excavate_ember` 1·2차 굴착 → `/vision/capture_verify` 재검증 FSM 1사이클 확인 (`use_mock_verify:=true`로 비전 없이 선행 검증 가능, 실제 `ember_vision`과 동시 기동 시 `false`)
  - *(2차)* 굴착 중 `/cmd_vel` 단일 발행자 규약(1.2절) 준수 확인
- **[D] 웹·브리지 (`ember_bridge/`, `web/`):**
  - `mock_bridge.py`로 `/ws/ros` + `POST /api/embers`를 시뮬레이션해 PC A/B 없이 웹 대시보드 E2E 선행 검증
  - 모든 REST/WS 좌표를 World(m)로 처리하고 `GET /api/map` 메타로 픽셀 변환 일치 확인

---

## 9. 변경 이력

| 버전 | 날짜 | 변경 내용 | 호환성 |
| :--- | :--- | :--- | :--- |
| v1.0 | 2026-12-10 | 최초 동결 | — |
| v1.1 | 2026-12-15 | 2차 통합 동기화: ① `/excavate_ember` 서버를 PC B `excavate_ember_server`로 명시(이름·타입 불변) ② `/excavate/arm_command`·`/excavate/arm_status` 토픽 신설(1.4절) ③ `/navigate_to_pose` 서버를 `depth_avoid_nav`로 명시 ④ `/cmd_vel` 단일 발행자 규약 추가 ⑤ 체크리스트 2차 항목 추가 | 하위 호환 (기존 이름·필드 변경 없음) |
| v1.2 | 2026-12-16 | 지중 잔불 굴착 흐름을 '굴착 → 관측 포즈(1.5 m) 후퇴 → 굴착 후 촬영' 반복(최대 3회)으로 변경, 2차 통합에서 `BEFORE_EXCAVATE` 미호출(`before_*_path` = `null`) 명시 (2.4절) | 하위 호환 (srv 정의·mode 값 불변) |
| v1.3 | 2026-12-16 | 재발화 방지용 의심 구역(`suspect`) DB 영구 보관 확장: `embers.stage` (`'confirmed'\|'suspect'`, 기본 `'confirmed'`) 컬럼 추가, `POST /api/embers`의 optional `stage` 및 `suspect` 스냅샷 선택 허용·동일 지점 `confirmed` 승격(Upsert), `/ws/client` `ember_recorded` 이벤트 추가 | 하위 호환 (기존 필드·기본값 `'confirmed'` 유지) |
| v1.4 | 2026-12-16 | 굴착 접근-리치 데드존 해소: `approach_standoff_m` `0.70→0.65 m`, 굴착 서버 리치 `0.65~0.95→0.52~0.77 m`(정밀 정렬 인정 범위 ±0.12 m·±8°와 일치, 1.3절), 2.1절 정밀 정렬 허용 오차 표기 갱신(±0.12 m, ±8°) / 굴착 서버·미션 매니저 타임아웃을 sim time 기준으로 전환, `/clock` 이 실제 3 s(`clock_stall_sec`) 멈추면 굴착은 `TIMEOUT`(message `SIM_CLOCK_STALLED: ...`)으로 중단 | 하위 호환 (토픽·필드·Enum 불변, 파라미터 값·신규 파라미터만 변경) |
| v1.5 | 2026-12-17 | 구현 동기화(문서를 실제 yaml에 맞춤): ① `approach_standoff_m` `0.65→0.48 m`(내리막에서도 갈퀴 접지 확보), 정밀 정렬 위치 허용 `±0.12→±0.25 m`(`fine_pos_tolerance`, 방향 `±8°` 유지), 굴착 서버 리치 `0.52~0.77→0.22~0.90 m` ② 문서에 누락돼 있던 구현 명시: `DELETE /api/missions`(미션·열원 DB 초기화), `/ws/client` `db_reset` 이벤트, PC B 디버그·내부 토픽(`/avoid/heading`, `/avoid/polar_inflated`, `/hotspot/*`, `/inspection/*`, `/eval/summary`, `/dataset/preview`)은 계약 외 내부용, 굴착 재시도 파라미터(`view_standoff_m`, `max_excavation_attempts`) ③ 1·2차 모두 Nav2 미사용(README·PRD 표기 정정) | 하위 호환 (토픽·필드·Enum 불변, 파라미터 값·확장 항목 문서화) |
| v1.6 | 2026-12-17 | 물 분사 진압 추가(2.8절): `/spray/command`·`/spray/status`·`/ember/suppression` 토픽, `capture_verify` mode `AFTER_SUPPRESS`, `MissionState` `SPRAY`, `POST /api/embers/suppression`, `ember_suppression` 이벤트, `embers` 진압 컬럼 6개 | `MissionState` 값 추가(수신 측 동시 갱신 필요), 나머지는 하위 호환 |
