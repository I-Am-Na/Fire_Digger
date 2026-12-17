# Fire_Digger

### 산불 지중 잔불 탐지·굴착 4족 보행 로봇 시스템

**NVIDIA Isaac Sim + ROS 2 Jazzy + FastAPI + React (Vite)** 기반의 3-PC 유선 LAN 분산 자율 순찰 및 잔불 관제 시스템입니다.
오픈소스를 최대한 활용해 빠르게 검증하는 **1차 MVP(평지 자율주행·지상 고열 탐지)**와, 실제 산불 현장 시나리오를 구현하는 **2차 고도화(험지 RL·지중 잔불 굴착·동적 알고리즘 전환)**의 2단계로 개발합니다.

---

## 1. 단계별 개발 로드맵 (1·2차 핵심 + 3차 확장)

| 구분                 | 1차 MVP (핵심 파이프라인 검증)                                                                                     | 2차 고도화 (실전 시나리오 확장)                                                                                                                                                                                                           |
| :------------------- | :----------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **지형 및 씬** | 평지 + 나무 장애물 + **지상 노출 고열 라벨**                                                                 | **산악 험지** + **열원 근처 에셋 온도 라벨 변화** 기반 지중 잔불 (2단계 라벨) + 고정 장애물(돌·뿌리)                                                                                                                         |
| **보행 제어**  | 공식 오픈소스 RL 보행 정책 (Unitree Go2 / Spot)                                                                    | **Isaac Lab PPO 험지 RL 파인튜닝 (`isaac_sim/rl/checkpoints/curriculum_phase5_best.pt`)** *(갈퀴 선부착 + 3차 소화 탱크 대비 `base` 질량/CoM DR 포함, 2차 통합 필수)*                                                         |
| **주행·회피** | Ground-Truth `/odom`·`/tf` + **사방 Depth 국소 회피** (`depth_avoid_nav_node`, `/follow_waypoints`) | 동일 Depth 회피 노드 + 의심 지점 정밀 접근(`/navigate_to_pose`, 열원 정면 0.48 m, Nav2 미사용)                                                                                                                                          |
| **잔불 탐지**  | OpenCV 컨투어 기반 노출 고열 탐지 + 3D 좌표 산출                                                                   | 1차(주변 에셋 온도 변화) → 2차(굴착 후 노출 재검증), **프론트엔드 탐지 알고리즘 동적 전환(OpenCV/YOLO)**                                                                                                                           |
| **굴착 동작**  | 생략 *(탐지 및 관제 연동 집중)*                                                                                  | **Spot Arm 끝단 볼트 체결형 갈퀴(Bolt-on Rake)** `/excavate_ember` 갈퀴 접지·고정 + **본체 저속 후진 2단계 긁기**(표층 낙엽 `0.05 m` / 부엽토 `0.15 m`) + 장애물 안전 중단 *(보행 베이스 ↔ 로봇암 역할·순서 조율)* |
| **웹 관제 UI** | 2D 맵 클릭 경로 지정, 로봇 위치·열원 마커, 듀얼 MJPEG 영상, 로그                                                  | **TSP 최단 경로 / ㄹ자 커버리지 경로 추천**, 알고리즘 전환 UI, **굴착 전/후 스냅샷 비교**                                                                                                                                     |

> **3차 고도화 (추후 확장):** 본체 후방 소화 약제 탱크(`2~3 kg`, 카운터밸런스 겸용) + 팔 끝단 경량 분사 노즐(`100~200 g`)을 부착해, 굴착·확정(`VERIFY`)된 잔불을 현장에서 직접 정밀 소화하고 열화상 온도 하강을 재검증하는 완결형 진화 파이프라인으로 확장합니다.

---

## 2. 3-PC 유선 LAN 분산 아키텍처

| 장비               | OS / 환경                         | 아키텍처 계층 및 주요 역할                                                                                                                                                                                                                                                                                                                                             |
| :----------------- | :-------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **GPU PC A** | Ubuntu 24.04Isaac Sim             | • USD 시뮬레이션 씬, 오픈소스 RL 보행 정책 *(2차: 험지 RL, 굴착 팔·갈퀴 브리지 `/excavate/arm_*`)*• OmniGraph ROS 2 Bridge (`/camera/rgb`, `/camera/depth`, `/camera/semantic`, `/camera/camera_info`, `/spot/<name>/depth`, `/odom`, `/tf`, `/clock`, `BEST_EFFORT`)                                                                         |
| **GPU PC B** | Ubuntu 24.04ROS 2 Jazzy(Fast DDS) | • `thermal_sim_node` (가상 열화상 생성), `hotspot_detector_node` (탐지 + Depth/TF 3D 좌표·중복 제거)• `depth_avoid_nav_node` (사방 Depth 국소 회피 + `/follow_waypoints`, `use_sim_time:=true`) • `mission_manager_node` (FSM) *(2차: `excavate_ember_server` 굴착 Action 서버)*, `web_video_server` (HTTP MJPEG), `api_bridge_node` (WS/REST) |
| **개인 PC**  | OS 무관(ROS 2 미설치)             | • **Backend (FastAPI):** REST API, WebSocket 브로커 *(2차: TSP·ㄹ자 경로 추천)*• **DB & Storage:** SQLite DB + 로컬 이미지 저장소 *(외부망 없이 단독 시연)*• **Frontend (React + Vite TS + Tailwind CSS):** 2D 탑뷰 맵 관제 대시보드                                                                                                         |

<!-- 생성한 아키텍처 다이어그램 경로 연결 -->

- 1차 MVP 아키텍처: `docs/images/architecture_phase1.png`
- 2차 고도화 아키텍처: `docs/images/architecture_phase2.png`

---

## 3. 구간별 통신 프로토콜 (총 4종)

| 구간                                      | 프로토콜                                    | 주요 데이터 및 역할                                                                                                                                                   |
| :---------------------------------------- | :------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **GPU PC A ↔ GPU PC B**            | **Fast DDS** (`rmw_fastrtps_cpp`)   | 센서 토픽(`/camera/*`, `/odom`, `/tf`, `/clock`) ↔ 주행 명령(`/cmd_vel`) *(2차: 굴착 팔 명령·상태 `/excavate/arm_command`·`/excavate/arm_status`)* |
| **GPU PC B → Frontend**            | **HTTP MJPEG** (`web_video_server`) | RGB + 가상 열화상 듀얼 영상 브라우저 직통 스트리밍                                                                                                                    |
| **GPU PC B ↔ Backend ↔ Frontend** | **WebSocket**                         | 로봇 실시간 위치, 미션 FSM 상태, 확정 웨이포인트 명령, 신규 마커 알림 *(2차: 탐지 알고리즘 전환)*                                                                   |
| **Frontend·PC B ↔ Backend**       | **REST API (HTTP)**                   | 미션 생성(`POST`), 이력·스냅샷 조회(`GET`), 탐지 스냅샷·3D 좌표 저장(`POST`) *(2차: TSP·ㄹ자 경로 계산)*                                                   |

---

## 4. 기능 플로우

### 1차 MVP (6단계)

1. **시뮬레이션 시작 (PC A):** 평지·나무 장애물·지상 고열 라벨 스폰 + 오픈소스 RL 보행 초기화
2. **순찰 경로 지정 및 전송 (개인 PC):** 간단 웹 UI에서 목표 지점 지정 → REST 미션 생성·WS 전송
3. **자율주행 순찰 및 센서 송신 (PC A & B):** 사방 Depth 국소 회피 주행(`/follow_waypoints` → `/cmd_vel`) + 센서·TF 발행
4. **지상 고열 열원 감지 및 3D 좌표 산출 (PC B):** OpenCV 가상 열화상 탐지 + Depth·TF World 좌표 변환
5. **백엔드 전송 및 UI 시각화 (개인 PC):** 열원 3D 좌표·스냅샷 REST 저장 + WS 실시간 맵 마킹
6. **순찰 계속 및 미션 완료 (개인 PC):** 잔여 웨이포인트 주행 완료 후 `IDLE` 전환

### 2차 고도화 (9단계)

1. 산악 험지·지중 잔불(주변 에셋 온도 라벨링) 스폰 + RL 험지 보행 초기화 → 2. TSP/ㄹ자 경로 생성 + 프론트엔드 탐지 알고리즘 선택 → 3. 험지 순찰 및 센서 송신 → 4. 1차 지중 잔불 의심 구역 감지 → 5. World 좌표 변환 및 `NavigateToPose` 접근 → 6. `/excavate_ember` Action 토양 굴착 → 7. 노출 잔불 2차 최종 확인 및 전/후 스냅샷 캡처 → 8. 관제 DB 저장 및 UI 시각화 → 9. 잔여 경로 순찰 재개 및 완료

<!-- 생성한 플로우 다이어그램 경로 연결 -->

- 1차 MVP 플로우: `docs/images/flow_phase1.png`
- 2차 고도화 플로우: `docs/images/flow_phase2.png`

---

## 5. 기술 스택

- **Simulation:** NVIDIA Isaac Sim, OmniGraph ROS 2 Bridge *(Phase 2: Isaac Lab `rsl_rl` PPO)*
- **Robotics:** ROS 2 Jazzy, Fast DDS, `nav2_msgs` 액션 타입(Nav2 본체 미사용), `depthimage_to_laserscan`, `web_video_server`
- **Vision & AI:** Python, OpenCV *(Phase 2: Ultralytics YOLO v8n/11n)*
- **Web & Data:** FastAPI, SQLite, React (Vite + TypeScript), Tailwind CSS

---

## 6. 4인 역할 분배 및 작업 디렉터리 (GPU 노트북 2대 기준)

| 담당자                | 역할         | 할당 장비           | 작업 디렉터리                                               | 1차 MVP 핵심 역할                                                                                                 | 2차 고도화 확장                                                                                                                                          |
| :-------------------- | :----------- | :------------------ | :---------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **전원 (공통)** | 문서 · 계약 | 공통                | `docs/`                                                   | `INTERFACE_SPEC.md` 동결, 3-PC 유선 LAN·DDS 연동                                                               | 통합 테스트, 트러블슈팅, 예외처리, 시연·발표                                                                                                            |
| **유성민 (A)**  | 시뮬레이션   | GPU 노트북 1 (PC A) | `isaac_sim/`                                              | 오픈소스 RL 보행 구동, 평지·나무·고열 USD 씬, OmniGraph Bridge, 2D 탑뷰 맵·`rosbag2` 배포                    | 산악 험지, 주변 에셋 온도 라벨링, Spot Arm 갈퀴 부착·후진 견인 2단계 긁기 물리·장애물 예외 처리, 보행-팔 상태 조율, 험지 RL(3차 탱크 대비 질량/CoM DR) |
| **송세진 (B)**  | 비전 · 탐지 | 일반 노트북         | `ros2_ws/src/ember_vision/`                               | `thermal_sim_node`, `hotspot_detector_node`(OpenCV+3D 좌표), 스냅샷 캡처, `web_video_server`                | 2단계 지중/노출 탐지, YOLO 파인튜닝, 동적 알고리즘 전환                                                                                                  |
| **이소은 (C)**  | 주행 · 통합 | GPU 노트북 2 (PC B) | `ros2_ws/src/ember_navigation/ros2_ws/src/ember_mission/` | `depth_avoid_nav_node` 사방 Depth 국소 회피 + `/follow_waypoints`, 단순 `mission_manager`, PC B 통합 Launch | `APPROACH·EXCAVATE·VERIFY` FSM, `NavigateToPose` 연동                                                                                              |
| **나연수 (D)**  | 웹 · 브리지 | 개인 PC             | `ros2_ws/src/ember_bridge/web/backend/``web/frontend/`    | 간단 FastAPI(REST/WS), SQLite + 로컬 스토리지, React UI, `api_bridge_node` + Mock 스크립트                      | TSP·ㄹ자 경로 추천, 알고리즘 전환 UI, 굴착 전/후 스냅샷 뷰어                                                                                            |

---

## 7. 디렉터리 구조

```text
.
├── docs/                       # [공통] 기획·명세·일정 문서 및 다이어그램
│   ├── PRD.md                  # 제품 요구사항 정의서
│   ├── INTERFACE_SPEC.md       # 4인 공통 ROS 2 / REST / WS / DB 인터페이스 명세서
│   └── images/                 # 아키텍처, 기능 플로우, 개발 일정 타임라인 이미지
├── isaac_sim/                  # [유성민] USD 씬, OmniGraph 설정, 보행·굴착 스크립트, 2D 탑뷰 맵
├── ros2_ws/src/
│   ├── ember_vision/           # [송세진] thermal_sim_node, hotspot_detector_node, YOLO 추론
│   ├── ember_navigation/       # [이소은] depth_avoid_nav_node (사방 Depth 국소 회피 + /follow_waypoints), launch
│   ├── ember_mission/          # [이소은] mission_manager_node (1차/2차 FSM)
│   └── ember_bridge/           # [나연수] api_bridge_node
└── web/
    ├── backend/                # [나연수] FastAPI, SQLite, 로컬 스냅샷 저장소, mock_bridge.py
    └── frontend/               # [나연수] React (Vite + TypeScript + Tailwind CSS)
```

> **협업 원칙:** 각자 담당 디렉터리 중심으로 작업해 Git 충돌을 최소화하며, 대용량 파일(`rosbag2`, 대용량 `.usd` 에셋, 학습 이미지, YOLO `.pt` 가중치 등)은 Git 대신 유선 LAN/공유 폴더로 전달합니다.

---

## 8. 개발 일정 및 타임라인 (11일 · 4명)

| 기간                       | 단계                           | 핵심 목표                                                                            |
| :------------------------- | :----------------------------- | :----------------------------------------------------------------------------------- |
| **금~토 (1~2일차)**  | 1차 MVP 구현 및 통합           | `INTERFACE_SPEC.md` 동결, 4인 병렬 구현 후 1차 6단계 E2E 완주 (`v1-mvp`)         |
| **일~화 (3~5일차)**  | 2차 고도화 구현                | 산악 험지·2단계 잔불·갈퀴 굴착·2차 FSM·TSP/ㄹ자·알고리즘 전환·RL/YOLO 파인튜닝 |
| **수~목 (6~7일차)**  | 통합 · 트러블슈팅 · 예외처리 | 3-PC 실연동 9단계 풀사이클 검증, 예외처리 완료 및 코드 동결 (`v2-final`)           |
| **금~일 (8~10일차)** | 시연 및 발표 준비              | 연속 리허설, 비상용 백업 영상 확보, 발표 자료(PPT) 제작 및 최종 점검                 |
| **월 (11일차)**      | 발표                           | 최종 발표 및 라이브 시연                                                             |

![개발 일정 타임라인](docs/images/개발_일정_타임라인.png)

---

## 9. 2차 통합 실행 명령어

### PC A:

기존 Isaac Sim(GUI)을 종료한 뒤 저장소 루트에서 실행합니다. (`run_standalone.sh`가 Isaac Python, CUDA, ROS 2 Jazzy, `ROS_DOMAIN_ID=116` 환경을 자동 설정하므로 `isaac_python run_standalone.py` 직접 실행 대신 스크립트 사용을 권장합니다.)

```bash
cd ~/Fire_Digger   # (또는 작업 디렉터리, 예: ~/rokey3_ws/Fire_Digger)
./run_standalone.sh

# 첫 실행 시 오류 추적용 상세 로그 권장
./run_standalone.sh --debug

# isaac_sim 폴더 내부에서 실행할 경우
../run_standalone.sh
```

- **자동 실행 항목:** Isaac Sim 실행 및 `Smooth_Trees.usda` 로드, ROS 2 Bridge 활성화, 탑뷰 지도 생성 및 웹 업로드, Spot·팔·갈퀴 배치, Phase 5 RL 보행 연결, 전면 카메라 및 사방 Depth 연결, Thermal View 및 YOLO 연결, 3인칭 후방·상공 추적 뷰포트 구성, 자동 Play 및 PC B 명령 대기
- **실행 옵션:**

| 명령                                 | 기능                |
| :----------------------------------- | :------------------ |
| `./run_standalone.sh`              | 전체 실행           |
| `./run_standalone.sh --check`      | 필수 파일 검사      |
| `./run_standalone.sh --no-play`    | 수동 Play 대기      |
| `./run_standalone.sh --no-upload`  | 웹 지도 업로드 제외 |
| `./run_standalone.sh --no-thermal` | 열화상 화면 제외    |
| `./run_standalone.sh --headless`   | GUI 없이 실행       |
| `./run_standalone.sh --debug`      | 상세 로그           |

### PC B:

```bash
cd ~/Fire_Digger/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch pc_b_bringup.launch.py web_ip:=<WEB_IP>
```

### 웹 PC:

```bash
# 터미널 1: Backend
cd ~/Fire_Digger/web/backend
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

```bash
# 터미널 2: Frontend
cd ~/Fire_Digger/web/frontend
npm run dev
```
