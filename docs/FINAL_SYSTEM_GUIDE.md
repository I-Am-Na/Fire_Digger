# Fire_Digger 3차 최종 시스템 완벽 이해 가이드

> **기준 시점:** 3차 고도화 구현 완료 (`docs/INTERFACE_SPEC.md` v1.6 및 PC A · PC B · 웹 실제 구현 코드 100% 반영, 통합 실행 상세는 [PHASE3_INTEGRATION_GUIDE.md](./PHASE3_INTEGRATION_GUIDE.md) 참조)
> 이 문서는 **Fire_Digger** 시스템 전체의 큰 그림(아키텍처·통신·전체 플로우)부터 6대 핵심 기능(탐지·굴착·물 분사 소화 진압 포함)의 세부 작동 로직까지 한 번에 이해할 수 있도록 정리한 최종 통합 가이드입니다.

---

## 0. 한눈에 보는 Fire_Digger (30초 요약)

**Fire_Digger**는 산불 진화 후 땅속에 숨어 있는 **지중 잔불**을 4족 보행 로봇(Spot + 팔·갈퀴·소화 노즐)이 험지를 스스로 순찰하며 찾아내고, **갈퀴로 땅을 긁어 노출시킨 뒤 재검증 및 물 분사 소화 진압까지 수행**해 관제 웹 대시보드에 실시간으로 보고하는 **3-PC 유선 LAN 분산 자율 관제 시스템**입니다.

| 구분 | 초기 기획(문서 초안) | **3차 최종 구현(현재 실제 코드)** |
| :--- | :--- | :--- |
| **자율주행** | Nav2 + Local Costmap | **Nav2 미사용** — 자체 구현 `depth_avoid_nav_node` (사방 Depth 국소 회피 + Coarse/Fine 정밀 정렬, `nav2_msgs` 액션 인터페이스만 호환) |
| **굴착 제어** | PC A에서 `/excavate_ember` 직접 실행 | **PC B `excavate_ember_server`가 FSM·안전 감시 주도** ↔ PC A `spot_arm_excavate_bridge`가 `/excavate/arm_command`·`/excavate/arm_status`로 7-DOF 팔·갈퀴 물리 실행 |
| **굴착·재검증** | 굴착 전/후 동일 위치 촬영 | 정면 **`0.48 m`에서 굴착** → 정면 **`1.50 m` 관측 포즈로 후퇴** → `/vision/capture_verify(AFTER_EXCAVATE)` 노출 확인 (**최대 3회 반복**, 1회차 `0.05 m` / 2회차+ `0.15 m`) |
| **소화 진압** | 3차 추후 확장 | **구현 완료 (`SPRAY` 상태):** 노출 확정 → `/spray/command` 노즐 조준·물 분사(6초) → `AFTER_SUPPRESS` 온도 재검증 → 실패 시 2초 재측정 후 1회 재분사 / `MANUAL_REQUIRED` 보고 |
| **프론트엔드** | Next.js (초안 표기) | **React (Vite + TypeScript + Tailwind CSS)** |
| **의심 잔불 기록** | 임시 마커만 표시 후 소멸 | **DB에 `stage="suspect"`로 영구 기록** → 굴착 확정 시 동일 ID(`0.8 m` 이내)를 `confirmed`로 **승격(Upsert)** → 진압 시 `suppression_status`·진압 스냅샷 갱신 |

---

## 1. 최종 시스템 아키텍처

![Fire_Digger 최종 시스템 아키텍처 (3차 고도화 완료)](./images/3차_시스템_아키텍처.png)

### 1.1 3-PC 분산 역할 분담

| 장비 | OS / 환경 | 핵심 역할 | 주요 실행 진입점 |
| :--- | :--- | :--- | :--- |
| **GPU PC A** | Ubuntu 24.04 · NVIDIA Isaac Sim | **물리 세계 & 로봇 본체:** 산악 험지(`Smooth_Trees.usda`) 시뮬레이션, Phase 5 험지 RL 보행(200 Hz 물리 / 50 Hz 추론), 7-DOF 팔·갈퀴 힘 제어 및 낙엽 쓸기, 물 분사 노즐 자동 조준·진압(`SprayController`), 가상 센서(전면 RGB/Depth/Semantic + 사방 Depth) 발행, 탑뷰 지도 자동 추출·업로드 | 3차: `./run_standalone_v3.sh` ([run_standalone_v3.py](../isaac_sim/run_standalone_v3.py))<br>2차: `./run_standalone.sh` ([run_standalone.py](../isaac_sim/run_standalone.py)) |
| **GPU PC B** | Ubuntu 24.04 · ROS 2 Jazzy (Fast DDS) | **로봇 두뇌(인지·판단·제어):** 가상 열화상 생성(진압 냉각 반영), 2단계 잔불 탐지(OpenCV/YOLO), 사방 Depth 회피 주행 및 정밀 접근, 6단계 미션 FSM(`SPRAY` 포함), 3단계 안전 굴착 서버, MJPEG 영상 스트리밍, 웹 브리지 | `ros2 launch pc_b_bringup.launch.py web_ip:=<IP> ground_truth_file:=<...embers_gt_v3.json>` ([pc_b_bringup.launch.py](../ros2_ws/pc_b_bringup.launch.py)) |
| **개인 PC** | OS 무관 (ROS 2 미설치) | **관제 센터(웹·DB·경로):** FastAPI REST/WebSocket 브로커, TSP·ㄹ자 경로 최적화 엔진, SQLite DB + 로컬 스냅샷/맵 저장소, React 2D 탑뷰 관제 대시보드(굴착·진압 마커/스냅샷 뷰어) | `uvicorn main:app` / `npm run dev` |

### 1.2 전역 좌표계(TF) 및 시간 동기화 원칙

- **전 구간 좌표 통일:** ROS 2, WebSocket, REST API, SQLite의 모든 2D/3D 좌표 `(x, y, z)`는 **`map`(= Sim World) 좌표계, 미터(m)** 단위입니다. (유일한 예외: 팔 IK 입력인 `/excavate/arm_command`의 `target_base_xyz`만 `base_link` 기준)
- **TF 트리:** `map` ─(정적 항등 `0,0,0`)→ `odom` ─(Isaac Sim GT)→ `base_link` ─(정적)→ `camera_link` ─(정적)→ `camera_optical_frame` (Z 전방, X 우측, Y 하방)
- **시뮬레이션 시간 동기화:** PC A가 `/clock`을 발행하고, **PC B의 모든 ROS 2 노드는 `use_sim_time:=true`**를 적용합니다. 시뮬레이션이 멈춰 `/clock`이 실제 3초 이상 정지하면 `ClockStallMonitor`가 안전 중단합니다.

---

## 2. 통신 구조 (4종 프로토콜 + PC B 내부 ROS 2)

쉽게 말해 **"무거운 센서·제어는 Fast DDS, 영상은 HTTP MJPEG 직통, 실시간 상태·명령은 WebSocket, 저장·조회·경로 계산은 REST API"**로 역할을 깔끔하게 분리했습니다.

```mermaid
flowchart LR
    subgraph PCA["GPU PC A (Isaac Sim)"]
        SIM["OmniGraph · RL · Arm Bridge"]
        MAPEX["export_topview_map"]
    end

    subgraph PCB["GPU PC B (ROS 2 Jazzy · Domain 116)"]
        NAV["depth_avoid_nav"]
        VIS["ember_vision (4노드)"]
        MIS["mission_manager & excavate_server"]
        BRG["api_bridge_node"]
        VID["web_video_server :8080"]
    end

    subgraph WEB["개인 PC (ROS 2 미설치)"]
        BACK["FastAPI Backend :8000"]
        DB[("SQLite + Static Files")]
        FRONT["React Frontend :5173"]
    end

    SIM -- "Fast DDS (BEST_EFFORT)\n/camera/*, /spot/*/{depth,camera_info}, /odom, /tf*, /clock" --> NAV & VIS
    SIM <-- "Fast DDS (RELIABLE)\n/cmd_vel, /excavate/arm_*, /spray/*" --> MIS
    NAV <-- "Action: /follow_waypoints, /navigate_to_pose" --> MIS
    VIS <-- "Topic: /ember/detected\nSrv: /vision/capture_verify" --> MIS
    VIS & MIS <-- "Topics: /mission/*, /vision/*, /ember/{detected,suppression}" --> BRG
    VIS -- "/camera/thermal_fake" --> VID
    SIM -- "/camera/rgb" --> VID

    MAPEX -. "REST: POST /api/map" .-> BACK
    BRG <-- "WS: /ws/ros (pose·state·cmd·heartbeat)" --> BACK
    BRG -- "REST: POST /api/embers, /api/embers/suppression" --> BACK
    BACK <--> DB
    BACK <-- "REST API + WS: /ws/client" --> FRONT
    VID -- "HTTP MJPEG (RGB + Thermal 직통)" --> FRONT
```

### 2.1 구간별 프로토콜 요약표

| 통신 구간 | 프로토콜 | QoS / 특징 | 주고받는 핵심 데이터 |
| :--- | :--- | :--- | :--- |
| **PC A ↔ PC B** | **Fast DDS** (`ROS_DOMAIN_ID=116`) | 센서 `BEST_EFFORT`, 제어 `RELIABLE` | **A→B:** `/camera/{rgb,depth,semantic,semantic_labels,camera_info}` (640×480), `/spot/{front,back,left,right}/{depth,camera_info}` (320×240), `/odom`, `/tf`, `/tf_static`, `/clock`, `/excavate/arm_status` (20Hz), `/spray/status` (2Hz)<br>**B→A:** `/cmd_vel`, `/excavate/arm_command`, `/spray/command` |
| **PC B 내부** | **Fast DDS (로컬)** | `RELIABLE` (상태 토픽은 `TRANSIENT_LOCAL`) | **Action:** `/follow_waypoints`, `/navigate_to_pose`, `/excavate_ember`<br>**Service:** `/vision/capture_verify` (`BEFORE_EXCAVATE` / `AFTER_EXCAVATE` / `AFTER_SUPPRESS`)<br>**Topic:** `/camera/thermal_fake`, `/ember/detected`, `/ember/suppression`, `/mission/command`, `/mission/state`, `/vision/set_algorithm`, `/vision/algorithm_status` |
| **PC B → Frontend** | **HTTP MJPEG** | `web_video_server` (:8080) 브라우저 직통 | `GET /stream?topic=/camera/rgb&type=mjpeg&quality=70`<br>`GET /stream?topic=/camera/thermal_fake&type=mjpeg&quality=80` |
| **PC B ↔ Backend** | **WebSocket + REST** | `/ws/ros` (2초 heartbeat, 6초 미수신 시 단절 판정) | **WS(B→Back):** `heartbeat`, `robot_pose` (8Hz), `mission_state`, `suspect_detected`, `algorithm_changed`<br>**WS(Back→B):** `mission_start`, `mission_stop`, `set_algorithm`<br>**REST(B→Back):** `POST /api/embers`, `POST /api/embers/suppression` (스냅샷 JPEG 멀티파트 업로드) |
| **Frontend ↔ Backend** | **REST + WebSocket** | `/ws/client` 다중 클라이언트 브로드캐스트 | **REST:** `/api/system/status`, `/api/map`(GET/POST), `/api/missions`(GET/POST/DELETE), `/api/missions/{id}/stop`, `/api/missions/{id}/embers`, `/api/path/{optimize-tsp,generate-coverage,visited}`, `/api/vision/algorithm`<br>**WS(Back→Front):** `ros_status`, `robot_pose`, `mission_state`, `ember_confirmed`, `ember_recorded`, `ember_suppression`, `suspect_detected`, `algorithm_changed`, `map_updated`, `visited_cleared`, `db_reset` |

---

## 3. 전체 기능 플로우 (10단계 E2E · 분기 포함)

![Fire_Digger 최종 기능 플로우 (3차 고도화 완료)](./images/3차_기능플로우.png)

### 한눈에 이해하는 두 가지 잔불 시나리오

1. **지상 노출 잔불을 만났을 때 (빠른 경로 — 굴착 없음):**
   - 순찰(`PATROL`) 중 열화상에서 **`180°C` 이상** (또는 주변 대비 `ΔT ≥ 120K`)의 노출 고열이 감지되면 `vision_spec_adapter`가 즉시 `stage: "confirmed"`로 `/ember/detected` 발행 → `api_bridge`가 스냅샷과 함께 `POST /api/embers` 업로드 → 관제 맵에 주황색 확정 마커 표시. 로봇은 멈추지 않고 계속 순찰합니다.
2. **지중 의심 잔불을 만났을 때 (2·3차 핵심 — 반복 굴착 · 재검증 · 물 분사 소화 진압 경로):**
   - 순찰 중 **`55~179°C`의 미지근한 열 확산** 또는 **YOLO 연기(smoke)**가 감지되면 `stage: "suspect"` 발행 → ① 웹 DB에 의심 기록 저장(`ember_recorded`) + 맵에 노란 점선 마커 표시, ② 동시에 `mission_manager`가 순찰을 잠시 멈추고 **`APPROACH(0.48m)` → `EXCAVATE(갈퀴 접지·후진 0.50m)` → `VERIFY(1.50m 후퇴 후 재검증)`** 사이클을 노출 확인될 때까지 **최대 3회** 반복합니다.
   - 굴착으로 낙엽·토양이 치워져 고온 잔불이 노출되면 `confirmed`로 승격(동일 DB ID 유지, 기존 의심 스냅샷을 `before_*`로 보존)된 뒤, **`SPRAY`(물 분사 6초) → `VERIFY(AFTER_SUPPRESS)`** 진압 사이클에 진입합니다.
   - 물 분사로 잔불·연기가 소멸하고 온도가 `100°C` 미만으로 떨어지면 `SUPPRESSED`로 보고되며, 1회차 미진압 시 `/hotspot/detections`로 2초간 열원 위치를 재측정해 1회 재분사(`max_spray_attempts=2`)합니다. 그래도 실패하면 `MANUAL_REQUIRED`(사람 확인 필요)로 보고한 뒤 잔여 웨이포인트 순찰로 복귀합니다.

---

## 4. 기능별 플로우 및 세부 작동 로직 (6대 핵심 기능)

### 기능 1. 산악 험지 시뮬레이션 & Phase 5 RL 보행 (GPU PC A)

**쉽게 이해하기:** `./run_standalone_v3.sh` (2차는 `./run_standalone.sh`) 하나로 험지 숲 씬 로드 → 탑뷰 지도 촬영·웹 업로드 → Spot + 7-DOF 팔·갈퀴·소화 키트 소환 → RL 보행 정책 기립 → 센서 연결까지 자동으로 완료됩니다.

- **5단계 자동 부팅 시퀀스 ([run_standalone_v3.py](../isaac_sim/run_standalone_v3.py) / [run_standalone.py](../isaac_sim/run_standalone.py)):**
  1. **씬 & 확장 로드:** `omni.usd.schema.flow`, `omni.flowusd`, `isaacsim.ros2.bridge` 3종 확장 활성화 후 `Smooth_Trees.usda` (지형·낙엽 더미·지중/노출 잔불·연기) 참조 로드. *(V3에서는 세션 레이어에서 `Tree_06·07` 및 `Ember_02`+연기를 비활성화하고 소화 키트를 부착)*
  2. **탑뷰 맵 추출·업로드:** 로봇 배치 전 상공 카메라로 탑뷰 맵을 촬영해 `POST /api/map`으로 자동 업로드. *(V2는 `isaac_sim/maps/` 저장 후 1회 업로드, V3는 `~/.cache/Fire_Digger/standalone_v3/maps/` 저장 후 백그라운드 스레드에서 2s→30s 지수 백오프 재시도)*
  3. **Spot + 팔·갈퀴·소화 키트 + Phase 5 RL 연결:** `SpotArmExcavateBridge`가 Spot과 7-DOF 팔·4발 갈퀴(`RakePhysicsCollider`)·`SprayController`를 배치하고 `curriculum_phase5_best.pt` 로드.
  4. **센서 그래프 연결:** 전면 RGB/Depth/Semantic(640×480) + 사방 회피 Depth(320×240) + `/odom`·`/tf`·`/clock` OmniGraph 구성.
  5. **뷰포트 & 자동 Play:** 후방 추적 카메라 + 상공 카메라 + 로컬 Thermal View 도킹 후 Play → Spot 기립 완료 시 PC B 명령 대기.
- **Phase 5 험지 RL 보행 세부 로직 ([spot_rl_policy.py](../isaac_sim/spot_rl_policy.py)):**
  - **신경망:** Isaac Lab PPO로 학습된 결정론적 Actor MLP (`235 → 512 → 256 → 128 → 12`, ELU).
  - **235차원 관측 벡터:** 속도 명령(3) + 본체 선속도(3)·각속도(3)·투영 중력(3) + 12관절 상대 위치(12)·속도(12)·이전 액션(12) + **지형 높이 스캔(187 = `1.6m × 1.0m` 영역을 `0.1m` 간격 17×11 격자로 Raycast)**.
  - **제어 주기 & 구동:** **200 Hz 물리 스텝(`dt=0.005s`) / 50 Hz 정책 추론(`DECIMATION=4`)**, 목표 관절각 `default_pos + 0.2 × action`, PD 게인(`kp=95.0, kd=2.5`), `base` 질량에 접힌 팔/갈퀴 + **3.0 kg 페이로드 보정**(3차 소화 탱크 대비 DR 중간값).

---

### 기능 2. 경로 생성 · 관제 UI · 상태 복구 (개인 PC)

**쉽게 이해하기:** 관제사는 2D 탑뷰 맵 위에서 점을 찍거나 사각형을 드래그해 경로를 만들고, 버튼 한 번으로 탐지 알고리즘(OpenCV/YOLO)을 바꾸며, 브라우저를 새로고침해도 진행 중인 미션과 마커가 그대로 복구됩니다.

```mermaid
flowchart LR
    U["관제사 입력\n(클릭 / 박스 드래그)"] --> P1{"경로 모드"}
    P1 -- "다중 점 클릭" --> TSP["POST /api/path/optimize-tsp\n(Nearest Neighbor + 2-opt)"]
    P1 -- "사각형 드래그" --> COV["POST /api/path/generate-coverage\n(ㄹ자 + 기탐색 구역 제외)"]
    TSP & COV --> START["POST /api/missions\n(DB RUNNING + WS mission_start)"]
    START --> LIVE["실시간 관제\n(/ws/client + Dual MJPEG)"]
```

- **경로 최적화 엔진 ([path_planner.py](../web/backend/path_planner.py)):**
  - **TSP 최단 경로 (`optimize_tsp`):** 로봇 현재 위치(`start`)에서 출발해 **탐욕적 최근접 이웃(Nearest Neighbor)**으로 초기 순서를 잡은 뒤, **2-opt 국소 탐색(최대 200회 반복)**으로 교차 경로를 풀어 총 이동 거리를 최소화합니다.
  - **ㄹ자 커버리지 (`generate_boustrophedon_coverage`):** 드래그한 사각형 영역을 `lane_spacing_m`(기본 `2.0 m`, `0.5~10.0 m`) 간격의 수평 레인으로 나누고, 로봇 현재 위치와 가장 가까운 꼭짓점부터 지그재그(ㄹ자) 경로를 생성합니다.
  - **기탐색 구역 자동 제외 (`exclude_visited`):** 로봇이 `IDLE`이 아닌 동안 이동한 궤적을 `0.5 m` 간격으로 누적 기록(`visited_points`, 최대 5,000점)해 두고, `exclude_visited=true`이면 반경 `max(0.5, spacing × 0.55)` 이내의 기탐색 구간을 잘라내어 **미탐색 구간만** ㄹ자로 생성합니다.
- **2D 맵 좌표 변환 ([coord.ts](../web/frontend/src/utils/coord.ts)):**
  - 프론트엔드 렌더링 레이어에서만 World(m) ↔ 이미지 픽셀(px)을 변환합니다: `px = (x - origin_x) / resolution`, `py = height_px - (y - origin_y) / resolution`, 로봇 화살표 회전각 `canvasRad = -rosYaw`.
- **새로고침·재연결 복구 & 경쟁 상태 방지 ([App.tsx](../web/frontend/src/App.tsx)):**
  - 접속/재연결 시 `bootstrapState()`가 `/api/system/status`, `/api/map`, `/api/missions`, `/api/path/visited`, 활성 미션의 `/embers`를 병렬 조회합니다.
  - 항목별 시퀀스 카운터(`wsMissionSeqRef`, `wsPoseSeqRef` 등)를 두어, **늦게 도착한 REST 응답이 최신 WebSocket 이벤트를 덮어쓰는 현상을 원천 차단**합니다.

---

### 기능 3. 사방 Depth 자율주행 & 2단계 정밀 접근 (PC B `ember_navigation`)

**쉽게 이해하기:** 2D LiDAR나 Nav2 대신 **로봇 앞·뒤·좌·우 4방향 Depth 카메라**로 360° 주변 장애물 지도를 실시간으로 만들고, 평소 순찰은 빠르게 회피 주행(Coarse)하다가 굴착 직전에는 3자유도 정밀 주차(Fine)로 목표 정면 `0.48 m`에 딱 맞춥니다.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> GO_TO_GOAL: /follow_waypoints 또는 /navigate_to_pose
    GO_TO_GOAL --> AVOID: 목표 방향 장애물 감지
    AVOID --> GO_TO_GOAL: 목표 방향 + 히스테리시스 개방
    AVOID --> ESCAPE: 전·좌·우 모두 < 0.3m 막힘
    ESCAPE --> GO_TO_GOAL: 좌/우 ≥ 1.2m 개방 (Tabu 등록)
    GO_TO_GOAL --> FINE_ALIGN: NavigateToPose 거리 ≤ 0.45m (직접 도킹 ≤ 0.35m)
    FINE_ALIGN --> ARRIVED: 거리 ≤ 0.25m & 각도 ≤ 8°
    GO_TO_GOAL --> ARRIVED: FollowWaypoints 거리 ≤ 0.45m
    ESCAPE --> FAILED: 8초 타임아웃
    FINE_ALIGN --> FAILED: 15초 타임아웃 / 충돌 위험
```

- **4방향 Depth 전처리 & 360° 극좌표 히스토그램 ([depth_avoid_nav_node.py](../ros2_ws/src/ember_navigation/ember_navigation/depth_avoid_nav_node.py), [polar_histogram.py](../ros2_ws/src/ember_navigation/ember_navigation/polar_histogram.py)):**
  1. `/spot/{front,back,left,right}/depth` (320×240, `pixel_stride=4`)를 3D 역투영하고 로봇 본체 영역(`0.55m × 0.25m + 0.25m`) 제거.
  2. **지면 높이 제거:** `terrain_height.npy` 기준 **`0.35 m ≤ z - ground_z ≤ 1.5 m`** 포인트만 장애물로 인정 → 낮은 낙엽은 밟고 지나가고, 바위·통나무·나무만 회피.
  3. `0.05 m` 복셀 다운샘플링 후 **`ObstacleMemory`(1.5초 유지)**에 저장해 카메라 사각지대를 보완하고, **72개 빈(5° 간격)**의 5번째 백분위수 거리로 360° `PolarGrid` 구성.
- **Coarse 회피 주행 ([avoid_planner.py](../ros2_ws/src/ember_navigation/ember_navigation/avoid_planner.py)):**
  - 장애물을 로봇 반폭+마진(`0.25 + 0.15 = 0.40 m`)만큼 팽창시키고, 자유 빈 중 `|각도 - 목표각| + Tabu 비용 + 0.3×|이전 방향 변화|`가 최소인 방향을 선택 (`v_max = 0.75 m/s`, 가속도 제한 적용).
  - 전·좌·우 모두 `0.3 m` 이내로 막히면 막다른 길 좌표를 **Tabu 목록(반경 1.5 m, 최대 20개)**에 등록하고 후방 우선으로 전방향 탈출(`ESCAPE`, `0.3 m/s`).
  - 스톨(15초간 0.1 m 미만 이동) 또는 무진전(40초간 0.3 m 미만 접근) 시 `FAILED` 반환.
- **Fine 3자유도 정밀 정렬 ([fine_align.py](../ros2_ws/src/ember_navigation/ember_navigation/fine_align.py)):**
  - `/navigate_to_pose`에서 COARSE 도착(`≤ 0.45 m`) 시 `FINE_ALIGN`으로 전환하며, 목표가 이미 `≤ 0.35 m`(`fine_direct_dock_dist`) 이내면 즉시 `FINE_ALIGN`으로 진입. `base_link` 기준 `(ex, ey, eyaw)` P-제어(`max_vx/vy=0.30 m/s, max_wz=0.55 rad/s`).
  - 각도 오차가 `25°` 초과면 제자리 회전 우선, 경사/낙엽 저항으로 1.5초 이상 정체 시 `vx` 부스트(최대 `+0.30 m/s`).
  - **수렴 조건:** 위치 `≤ 0.25 m` AND 방향 `≤ 8°` (`0.1396 rad`).
- **`/cmd_vel` 단일 발행자 규약:** `publish_zero_when_idle: false`로 설정되어 대기 중에는 정지 명령 1회 후 발행을 멈추므로, 굴착 중 `excavate_ember_server`의 후진 명령과 절대 충돌하지 않습니다.

---

### 기능 4. 가상 열화상 · 2단계 잔불 탐지 · OpenCV/YOLO 전환 (PC B `ember_vision`)

**쉽게 이해하기:** `ember_vision`은 **가상 열화상 생성(`thermal_sim`) → 후보 탐지·3D 추적(`hotspot_detector`) → 인터페이스 규격 분류·재검증(`vision_spec_adapter`)**의 3단 파이프라인으로 동작하며, 런타임에 OpenCV와 YOLO를 무중단 전환합니다.

```mermaid
flowchart LR
    SIM["/camera/semantic + depth + rgb"] --> TH["thermal_sim_node\n(/thermal/image_raw, /camera/thermal_fake)"]
    TH --> HD["hotspot_detector_node\n(OpenCV Threshold ↔ YOLO best.pt\n+ 3D 역투영 + Cut-off 거절 + 3프레임 추적)"]
    HD -- "/hotspot/suspects" --> AD["vision_spec_adapter_node\n(2단계 자동 분류 & 중복 제거\n+ /vision/capture_verify 서비스)"]
    AD -- "≥180°C → stage: confirmed" --> BRG["api_bridge (즉시 DB 등록)"]
    AD -- "<180°C / smoke → stage: suspect" --> MIS["mission_manager (접근·굴착 트리거)"]
```

- **1단 — 가상 열화상 생성 ([thermal_sim_node.py](../ros2_ws/src/ember_vision/ember_vision/thermal_sim_node.py)):**
  - 시맨틱 라벨 + Depth + `embers_gt_v3.json`(V2는 `embers_gt.json`) 기반으로 배경 `20°C`, 지중 잔불 열 확산(최대 반경 `5.0 m`, 감쇠 길이 `1.0 m`), 노출 잔불(`+150 K` 이상)을 물리 모델로 합성해 `/thermal/image_raw`(°C, `32FC1`)와 컬러맵 `/camera/thermal_fake`(`bgr8`)를 발행합니다. `/spray/status`를 구독해 착탄 진압된(`extinguished`) 지점 반경 `0.5 m`의 열원을 냉각(제거)합니다.
- **2단 — 탐지·3D 투영·추적 ([hotspot_detector_node.py](../ros2_ws/src/ember_vision/ember_vision/hotspot_detector_node.py), [detection.py](../ros2_ws/src/ember_vision/ember_vision/detection.py), [tracking.py](../ros2_ws/src/ember_vision/ember_vision/tracking.py)):**
  - **OpenCV 모드 (`threshold`):** 배경 온도 대비 `ΔT > 3.0 K` 영역을 모폴로지(`5×5`) + 연결 요소(`≥ 30 px`)로 추출하고, 넓게 퍼진 열 확산 덩어리는 `find_heat_peaks`로 개별 피크로 분리합니다.
  - **YOLO 모드 (`yolo`):** 파인튜닝된 `best.pt`(`conf=0.60`, `imgsz=640`) 로드. 연기(`smoke`) 모델이면 `/camera/rgb`를 동적 구독해 RGB 연기 탐지 + 열화상 융합을 수행하고, 열점(`hotspot`) 모델이면 3채널 정규화 열화상을 추론합니다. 로드 실패 시 자동으로 `threshold`로 폴백합니다.
  - **3D 좌표 & 오탐 방어:** Spot 팔/갈퀴 오인식을 막기 위해 **`0.60 m ~ 3.0 m`** 범위의 강건한 깊이(`robust_depth`)만 사용해 TF로 `map` 3D 좌표로 역투영합니다. 화면 테두리(`3 px`)나 나무 등 차폐물 경계(`0.3 m` 단차)에 잘린 열점은 `reject_cut_off`로 거절합니다.
  - **추적 (`SuspectRegistry`):** 서로 다른 **3프레임 이상(`min_hits=3`)** 연속 관측되어야 정식 `suspect`로 승격하며, 수평 `1.0 m` 이내 관측은 하나로 병합합니다. 새 `mission_id`가 들어오면 캐시를 초기화합니다.
- **3단 — 2단계 분류 & 굴착 후 재검증 ([vision_spec_adapter_node.py](../ros2_ws/src/ember_vision/ember_vision/vision_spec_adapter_node.py)):**
  - **자동 분류 (`PATROL` 상태일 때만 발행):**
    - 연기 단독(`source == 'smoke'`) → 무조건 `suspect`
    - 열점 중 **`max_temp_c ≥ 180.0°C` 또는 `max_dt_k ≥ 120.0 K`** → 즉시 `confirmed` (스냅샷 저장 후 발행)
    - 그 외 저온 열 확산 → `suspect` (굴착 대상)
  - **중복 억제:** 동일/상위 단계 `0.5 m` 이내 중복 차단, 이미 확정된(`confirmed`) 지점 반경 `1.2 m` 이내의 후속 `suspect` 차단.
  - **`/vision/capture_verify` (`AFTER_EXCAVATE` / `AFTER_SUPPRESS`):** 의심 좌표를 현재 열화상 ROI(반경 `0.3 m`, 최소 8px)에 투영하고 최신 프레임(`≤ 2.0s`)인지 검증합니다. `AFTER_EXCAVATE`에서 `≥ 180°C` 또는 `ΔT ≥ 120 K`이면 `verified=True` 반환과 함께 `/ember/detected`(`stage="confirmed"`)를 발행하며, `AFTER_SUPPRESS`에서는 측정 최고 온도가 **`suppressed_max_temp_c` (`100.0°C`) 미만**일 때 `verified=True`(진압 확인)와 진압 후 스냅샷 경로를 반환합니다.

---

### 기능 5. 미션 FSM & 갈퀴 후진 견인 굴착 · 안전 중단 (PC B `ember_mission` ↔ PC A Arm Bridge)

**쉽게 이해하기:** 로봇 팔 힘만으로는 땅을 파기 어렵기 때문에, **① 정지 상태에서 팔을 내려 갈퀴를 땅에 박고(`POSITIONING`) → ② 팔을 버틴 채 로봇 본체가 천천히 뒷걸음질(`DIGGING`, 0.50 m)치며 낙엽·흙을 긁어낸 뒤 → ③ 팔을 접고(`RETRACTING`) → ④ 1.50 m 뒤로 물러나 카메라로 확인(`VERIFY`)**하는 2인 3각 협업 구조입니다.

```mermaid
sequenceDiagram
    participant MM as mission_manager (PC B)
    participant NAV as depth_avoid_nav (PC B)
    participant EX as excavate_ember_server (PC B)
    participant ARM as spot_arm_excavate_bridge (PC A)
    participant VIS as vision_spec_adapter (PC B)

    Note over MM: PATROL 중 suspect 수신 → /follow_waypoints 취소
    loop 최대 3회 (1회차 0.05m / 2~3회차 0.15m)
        MM->>NAV: /navigate_to_pose (정면 0.48m dig_pose)
        NAV-->>MM: 정밀 정렬 완료 (±0.25m, ±8°)
        MM->>EX: /excavate_ember Goal (dig_depth, drag=0.50m)
        EX->>ARM: /excavate/arm_command (POSITION)
        ARM-->>EX: /excavate/arm_status (PLANTED, contact=true)
        EX->>ARM: /excavate/arm_command (HOLD) + /cmd_vel (-0.35 m/s 후진)
        Note over EX,ARM: 0.25m 후진 시 EXPOSE 로그, 0.50m 도달 시 완료 (낙엽 물리 쓸기)
        EX->>ARM: /cmd_vel (0) + /excavate/arm_command (RETRACT)
        ARM-->>EX: /excavate/arm_status (STOWED)
        EX-->>MM: ExcavateEmber Result (success)
        MM->>NAV: /navigate_to_pose (정면 1.50m view_pose)
        MM->>VIS: /vision/capture_verify (AFTER_EXCAVATE)
        VIS-->>MM: verified=true (확정 시 루프 종료) / false (재시도)
    end
    Note over MM: PATROL 복귀 → 잔여 웨이포인트 계속 순찰
```

- **미션 매니저 FSM ([mission_manager_node.py](../ros2_ws/src/ember_mission/ember_mission/mission_manager_node.py), [mission_core.py](../ros2_ws/src/ember_mission/ember_mission/mission_core.py)):**
  - `APPROACH` 포즈는 열원 정면 **`0.48 m`**(`dig_pose`), `VERIFY` 포즈는 같은 직선상 **`1.50 m`**(`view_pose`, 전방 카메라 수직 시야 `±33°` 확보용).
  - `VERIFY` 실패 코드에 따라 자동 복구: 프레임 지연(`NO_FRAME`/`STALE_FRAME`/`SAME_FRAME`)은 0.6초 대기 후 재시도, 시야 이탈(`OUT_OF_FOV`/`BEHIND_CAMERA`)은 `view_pose` 재정렬 후 재시도(최대 2회).
  - 치명 실패(`RETRACT_TIMEOUT`, `SIM_CLOCK_STALLED`)만 미션 전체를 `IDLE(FAILED)`로 중단하고, 일반 굴착 실패(`OBSTRUCTION`, `BACK_BLOCKED`, `TIP_RISK`, `OUT_OF_REACH`)는 해당 의심 지점만 포기하고 `PATROL`로 안전 복귀합니다.
- **굴착 Action 서버 3단계 & 6대 안전 가드 ([excavate_ember_server_node.py](../ros2_ws/src/ember_mission/ember_mission/excavate_ember_server_node.py), [excavation_core.py](../ros2_ws/src/ember_mission/ember_mission/excavation_core.py)):**
  - **사전 검사:** 리치(`base_link` 전방 **`0.22 ~ 0.90 m`**, 좌우 **`|y| ≤ 0.35 m`**) 벗어나면 `OUT_OF_REACH`, 후방 Depth 여유 거리 `< 0.80 m` (`0.50m + 0.30m`)이면 `BACK_BLOCKED`로 즉시 거절.
  - **`POSITIONING` (0~28%):** 정지 상태로 `cmd="POSITION"` 전송 → PC A에서 `PLANTED` 수신 시 `DIGGING` 전환.
  - **`DIGGING` (30~85%):** `cmd="HOLD"` 유지 + 본체 후진(`-0.35 m/s`, 0.8초 소프트 스타트 + 방향 유지 P-제어 `kp=0.8`). `0.25 m` 후진 시 `EXPOSE` 신호, `0.50 m` 도달 시 `RETRACTING` 전환.
  - **`RETRACTING` (85~100%):** `0.30 s` 정지 유지 후 `cmd="RETRACT"` 전송 → `STOWED` 확인 후 종료 (6초 초과 시 `RETRACT_TIMEOUT`).
  - **실시간 안전 감시(20 Hz):**
    - `TIP_RISK`: 본체 Roll/Pitch 중 하나라도 **`28.0°`** 초과 시 즉시 정지·복귀.
    - `BACK_BLOCKED`: 후진 중 후방 장애물 **`0.35 m`** 이내 접근 시 즉시 정지·복귀.
    - `OBSTRUCTION`: PC A `OBSTRUCTED` 보고, 팔 관절 오차 **`0.25 rad`** 초과, 또는 **`2.5초`** 이상 속도 `< 0.03 m/s` 정체 시 즉시 정지·복귀.
    - `SIM_CLOCK_STALLED`: `/clock`이 실제 3초 정지 시 즉시 정지·복귀.
- **PC A 7-DOF 팔·갈퀴 및 물 분사 제어 ([spot_arm_excavate_bridge.py](../isaac_sim/spot_arm_excavate_bridge.py), [spray_controller.py](../isaac_sim/spray_controller.py)):**
  - `POSITION` 시 목표 너머 `+0.14 m` 지점 상공(`+0.44 m`)에서 `0.24 m/s`로 하강하며, PhysX `ContactSensor` + 지면 침투 스프링-마찰 모델로 수직력 `fz`가 **`8.0 N`(얕음) / `20.0 N`(깊음)**에 도달하면 `PLANTED` 전환합니다(하강 중 `FORCE_SENSOR_TIMEOUT_S = 10.0초` 내 미접촉 시 `OBSTRUCTED`).
  - `HOLD` 중에는 어드미턴스 힘 제어로 목표 수직력 **`12.0 N`(얕음) / `28.0 N`(깊음)**을 추종하며, 견인 저항 `fx > 75 N`이면 살짝 들어 부하를 완화하고 **`fx > 115 N`**이면 `OBSTRUCTED`를 선언합니다. 동시에 `LitterRake.update(tips)`가 갈퀴 끝단 궤적에 따라 낙엽 더미를 물리적으로 쓸어냅니다.
  - **물 분사 소화 (`SPRAY`):** 노출 확정 후 `mission_manager`가 `/spray/command` (`START`, 6초)를 보내면 PC A `SprayController`가 `AIMING → SPRAYING → STOWING → DONE|FAILED` 순으로 2-DOF 노즐을 자동 조준·분사합니다. 물줄기가 잔불 원판(반경 `7.5 cm`) 안에 `1.0초` 이상 착탄하면 원판과 연기를 소멸시키고 `/spray/status` (`extinguished`)를 발행합니다. PC B는 `AFTER_SUPPRESS` 재검증 실패 시 `/hotspot/detections`로 2초간 열원을 재측정해 1회 재분사하며, 최종 결과를 `/ember/suppression` (`SUPPRESSED` / `MANUAL_REQUIRED`)으로 보고합니다.

---

### 기능 6. 브리지 신뢰성 · DB 의심→확정 승격 · 듀얼 영상 (PC B Bridge ↔ 개인 PC)

**쉽게 이해하기:** 네트워크가 잠깐 흔들려도 미션 상태나 잔불 스냅샷이 유실되지 않도록 버퍼링·재시도·원자적 파일 저장을 적용했고, 같은 자리에서 의심→확정으로 이어질 때 마커가 중복되지 않고 하나로 깔끔하게 합쳐집니다.

- **`api_bridge_node` 신뢰성 설계 ([api_bridge_node.py](../ros2_ws/src/ember_bridge/ember_bridge/api_bridge_node.py), [bridge_core.py](../ros2_ws/src/ember_bridge/ember_bridge/bridge_core.py)):**
  - ROS 스핀 스레드와 `asyncio` I/O 스레드를 분리하고, `OutboundWsBuffer`가 `robot_pose`(8 Hz)는 최신 1건으로 병합해 중요 이벤트(`mission_state`, 최대 500건 큐)가 밀리지 않게 보호합니다. WS 재연결 시 최신 `mission_state`를 자동 재전송합니다.
  - `POST /api/embers` 및 `POST /api/embers/suppression` 멀티파트 업로드는 연결 오류·`502/503/504`에서만 최대 3회 재시도하고, `ReadTimeout`/4xx/500은 중복 DB 기록 방지를 위해 재시도하지 않습니다.
- **SQLite `suspect → confirmed` 원자적 승격 및 진압 기록 ([database.py](../web/backend/database.py)):**
  - `suspect` 수신 시: 같은 미션 내 `0.8 m` 이내에 이미 `confirmed`가 있으면 무시, `0.5 m` 이내 `suspect`가 있으면 최고 온도·신뢰도만 병합, 아니면 신규 INSERT 후 `ember_recorded` 푸시.
  - `confirmed` 수신 시: 같은 미션 내 **`0.8 m` 이내 `suspect`가 있으면 기존 ID를 그대로 재사용해 `confirmed`로 승격(Upsert)**하며, 기존 `suspect`의 RGB/열화상 스냅샷을 `before_rgb_url`/`before_thermal_url`로 자동 보존합니다.
  - 진압 보고(`record_suppression`) 수신 시: 같은 미션 내 `0.8 m` 이내 `confirmed` 열원의 진압 컬럼 6개(`suppression_status`, `suppression_attempts`, `suppressed_rgb_url`, `suppressed_thermal_url`, `suppressed_temp_c`, `suppressed_at`)와 `_suppressed_{rgb|thermal}.jpg`를 갱신하고 `/ws/client`로 `ember_suppression`을 브로드캐스트합니다.
  - 파일 저장은 `.tmp` 임시 파일 → 원자적 `rename`으로 처리하며 예외 시 DB와 파일을 함께 롤백합니다.
- **듀얼 MJPEG & 비교 모달 ([VideoPanel.tsx](../web/frontend/src/components/VideoPanel.tsx), [EmberModal.tsx](../web/frontend/src/components/EmberModal.tsx)):**
  - `VideoPanel`은 PC B `web_video_server`(:8080)에 `<img>`로 직통 연결하고, 끊김 시 3초마다 캐시 버스터(`_t=<ts>`)로 자동 재연결합니다.
  - `EmberModal`은 `before_*_url`이 존재하면 **4분할 굴착 전/후 비교 뷰**를(없으면 2분할 RGB/열화상 뷰), 진압 결과가 기록된 경우 **진압 상태 배너(`진압 완료` / `직접 확인 필요`)·시도 횟수·진압 후 온도 및 진압 후 RGB/열화상 2장(최대 6장)**을 함께 표시합니다.
