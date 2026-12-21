# Fire_Digger

### 산불 지중 잔불 탐지·굴착·소화 4족 보행 로봇 시스템

**NVIDIA Isaac Sim + ROS 2 Jazzy + FastAPI + React (Vite)** 기반의 3-PC 유선 LAN 분산 자율 순찰 및 잔불 관제 시스템입니다.
**1차 MVP(평지 자율주행·지상 고열 탐지)** → **2차 고도화(험지 RL·지중 잔불 굴착·동적 알고리즘 전환)** → **3차 고도화(물 분사 소화 진압·온도 재검증·관제 UI 진압 연동)**까지 구현 완료되었습니다.

> **브랜치 및 관련 저장소 안내**
> - **`main` (현재 브랜치):** 최종 V3 통합 실행에 필요한 핵심 코드·에셋·문서 중심으로 깔끔하게 유지합니다.
> - **`archive/legacy` 브랜치:** 개발 과정의 실험 스크립트, 구버전 씬, 세만틱 테스트 스크린샷, RL 학습 영상 등 전체 실험 부산물을 보존하고 있습니다.
> - **[A3E-Spot-RL](https://github.com/I-Am-Na/A3E-Spot-RL):** 험지·가변 하중 대응 Spot RL 보행 정책의 Isaac Lab 학습 파이프라인, 커리큘럼 설정, 평가 리포트 및 모니터링 대시보드는 별도 저장소로 분리 관리합니다.

---

## 1. 단계별 개발 로드맵 (1·2·3차 완료)

| 구분                 | 1차 MVP (핵심 파이프라인 검증)                                                                                     | 2차 고도화 (실전 시나리오 확장)                                                                                                                                                                                                           |
| :------------------- | :----------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **지형 및 씬** | 평지 + 나무 장애물 + **지상 노출 고열 라벨**                                                                 | **산악 험지** + **열원 근처 에셋 온도 라벨 변화** 기반 지중 잔불 (2단계 라벨) + 고정 장애물(돌·뿌리)                                                                                                                         |
| **보행 제어**  | 공식 오픈소스 RL 보행 정책 (Unitree Go2 / Spot)                                                                    | **Isaac Lab PPO 험지 RL 파인튜닝 (`isaac_sim/rl/checkpoints/curriculum_phase5_best.pt`)** *(갈퀴 선부착 + 3차 소화 탱크 대비 `base` 질량/CoM DR 포함, 2차 통합 필수)*                                                         |
| **주행·회피** | Ground-Truth `/odom`·`/tf` + **사방 Depth 국소 회피** (`depth_avoid_nav_node`, `/follow_waypoints`) | 동일 Depth 회피 노드 + 의심 지점 정밀 접근(`/navigate_to_pose`, 열원 정면 0.48 m, Nav2 미사용)                                                                                                                                          |
| **잔불 탐지**  | OpenCV 컨투어 기반 노출 고열 탐지 + 3D 좌표 산출                                                                   | 1차(주변 에셋 온도 변화) → 2차(굴착 후 노출 재검증), **프론트엔드 탐지 알고리즘 동적 전환(OpenCV/YOLO)**                                                                                                                           |
| **굴착 동작**  | 생략 *(탐지 및 관제 연동 집중)*                                                                                  | **Spot Arm 끝단 볼트 체결형 갈퀴(Bolt-on Rake)** `/excavate_ember` 갈퀴 접지·고정 + **본체 저속 후진 2단계 긁기**(표층 낙엽 `0.05 m` / 부엽토 `0.15 m`) + 장애물 안전 중단 *(보행 베이스 ↔ 로봇암 역할·순서 조율)* |
| **웹 관제 UI** | 2D 맵 클릭 경로 지정, 로봇 위치·열원 마커, 듀얼 MJPEG 영상, 로그                                                  | **TSP 최단 경로 / ㄹ자 커버리지 경로 추천**, 알고리즘 전환 UI, **굴착 전/후 스냅샷 비교**                                                                                                                                     |

> **3차 고도화 (구현 완료 — V3):** 본체 소화 키트 + 팔 끝단 분사 노즐(`WaterSpray`, `SprayController`)을 부착해, 굴착·확정(`VERIFY`)된 잔불을 `/spray/command`로 자동 조준·물 분사(6초)하고 `AFTER_SUPPRESS` 열화상 온도 하강(`100°C` 미만)을 재검증해 관제 UI(`SUPPRESSED` / `MANUAL_REQUIRED`)까지 연동합니다. 상세 실행은 [docs/PHASE3_INTEGRATION_GUIDE.md](docs/PHASE3_INTEGRATION_GUIDE.md)를 참조하세요.

---

## 2. 3-PC 유선 LAN 분산 아키텍처

| 장비 | OS / 환경 | 아키텍처 계층 및 주요 역할 |
| :--- | :--- | :--- |
| **GPU PC A** | Ubuntu 24.04 · Isaac Sim | • USD 시뮬레이션 씬, Phase 5 험지 RL 보행 정책, 굴착 팔·갈퀴 및 물 분사 브리지 (`/excavate/arm_*`, `/spray/*`)<br>• OmniGraph ROS 2 Bridge (`/camera/{rgb,depth,semantic,camera_info}`, `/spot/<name>/{depth,camera_info}`, `/odom`, `/clock` = `BEST_EFFORT`; `/camera/semantic_labels`, `/tf`, `/tf_static` = `RELIABLE`) |
| **GPU PC B** | Ubuntu 24.04 · ROS 2 Jazzy (Fast DDS) | • `ember_vision`: `thermal_sim_node`, `hotspot_detector_node`, `inspection_node`, `vision_spec_adapter_node`, `web_video_server` (HTTP MJPEG)<br>• `ember_navigation`: `depth_avoid_nav_node` (사방 Depth 국소 회피 + `/follow_waypoints`·`/navigate_to_pose`, `use_sim_time:=true`)<br>• `ember_mission`: `mission_manager` (6단계 FSM, `SPRAY` 포함), `excavate_ember_server` (굴착 Action 서버)<br>• `ember_bridge`: `api_bridge_node` (WS/REST) |
| **개인 PC** | OS 무관 (ROS 2 미설치) | • **Backend (FastAPI):** REST API, WebSocket 브로커, TSP·ㄹ자 경로 추천, 진압 보고 처리<br>• **DB & Storage:** SQLite DB + 로컬 이미지 저장소 *(외부망 없이 단독 시연)*<br>• **Frontend (React + Vite TS + Tailwind CSS):** 2D 탑뷰 맵 관제 대시보드 (굴착·진압 마커 및 스냅샷 뷰어) |

<!-- 아키텍처 다이어그램 -->

- 1차 MVP 아키텍처: [docs/images/1차_시스템_아키텍처.png](docs/images/1차_시스템_아키텍처.png)
- 2차 고도화 아키텍처: [docs/images/2차_시스템_아키텍처.png](docs/images/2차_시스템_아키텍처.png)
- **3차 고도화(최종) 아키텍처:** [docs/images/3차_시스템_아키텍처.png](docs/images/3차_시스템_아키텍처.png)

---

## 3. 구간별 통신 프로토콜 (총 4종)

| 구간 | 프로토콜 | 주요 데이터 및 역할 |
| :--- | :--- | :--- |
| **GPU PC A ↔ GPU PC B** | **Fast DDS** (`rmw_fastrtps_cpp`) | 센서(`/camera/*`, `/spot/<name>/{depth,camera_info}`, `/odom`, `/tf`, `/tf_static`, `/clock`) ↔ 제어(`/cmd_vel`, `/excavate/arm_command`·`/excavate/arm_status`, `/spray/command`·`/spray/status`) |
| **GPU PC B → Frontend** | **HTTP MJPEG** (`web_video_server`) | RGB + 가상 열화상 듀얼 영상 브라우저 직통 스트리밍 |
| **GPU PC B ↔ Backend ↔ Frontend** | **WebSocket** | 로봇 실시간 위치, 미션 FSM 상태(`SPRAY` 포함), 웨이포인트 명령, 의심/확정/진압 알림(`suspect_detected`, `ember_recorded`, `ember_confirmed`, `ember_suppression`), 알고리즘 전환, 맵/DB 갱신 |
| **Frontend·PC B ↔ Backend** | **REST API (HTTP)** | 미션 생성·조회·초기화(`/api/missions`), 열원·진압 업로드(`POST /api/embers`, `POST /api/embers/suppression`), 동적 맵(`GET/POST /api/map`), TSP·ㄹ자·방문 구역(`/api/path/*`), 알고리즘 전환(`/api/vision/algorithm`) |

---

## 4. 기능 플로우

### 1차 MVP (6단계)

1. **시뮬레이션 시작 (PC A):** 평지·나무 장애물·지상 고열 라벨 스폰 + 오픈소스 RL 보행 초기화
2. **순찰 경로 지정 및 전송 (개인 PC):** 간단 웹 UI에서 목표 지점 지정 → REST 미션 생성·WS 전송
3. **자율주행 순찰 및 센서 송신 (PC A & B):** 사방 Depth 국소 회피 주행(`/follow_waypoints` → `/cmd_vel`) + 센서·TF 발행
4. **지상 고열 열원 감지 및 3D 좌표 산출 (PC B):** OpenCV 가상 열화상 탐지 + Depth·TF World 좌표 변환
5. **백엔드 전송 및 UI 시각화 (개인 PC):** 열원 3D 좌표·스냅샷 REST 저장 + WS 실시간 맵 마킹
6. **순찰 계속 및 미션 완료 (개인 PC):** 잔여 웨이포인트 주행 완료 후 `IDLE` 전환

### 2·3차 고도화 (10단계 · 소화 진압 및 분기 포함)

1. 산악 험지·지중 잔불·연기 스폰 + Phase 5 RL 보행 & 탑뷰 맵 업로드 → 2. TSP/ㄹ자 경로 생성 + OpenCV/YOLO 알고리즘 선택 → 3. 험지 순찰 및 센서 송신 → 4. 1차 지중 잔불 의심 구역 감지(`suspect`) → 5. 정면 `0.48 m` 정밀 접근 및 `/excavate_ember` 토양 굴착(최대 3회) → 6. 정면 `1.50 m` 후퇴 관측 및 노출 잔불 확정(`confirmed`) → 7. **물 분사 소화 진압(`SPRAY`, 6초)** → 8. **진압 재검증(`AFTER_SUPPRESS`) 및 미진압 시 1회 재분사 / `MANUAL_REQUIRED` 판단** → 9. 관제 DB 저장 및 UI 시각화 → 10. 잔여 경로 순찰 재개 및 완료(`IDLE`)

<!-- 플로우 다이어그램 -->

- 1차 MVP 플로우: [docs/images/1차_기능플로우.png](docs/images/1차_기능플로우.png)
- 2차 고도화 플로우: [docs/images/2차_기능플로우.png](docs/images/2차_기능플로우.png)
- **3차 고도화(최종) 플로우:** [docs/images/3차_기능플로우.png](docs/images/3차_기능플로우.png)

---

## 5. 기술 스택

- **Simulation:** NVIDIA Isaac Sim, OmniGraph ROS 2 Bridge *(Phase 2: Isaac Lab `rsl_rl` PPO, Phase 3: Flow WaterSpray)*
- **Robotics:** ROS 2 Jazzy, Fast DDS, `nav2_msgs` 액션 타입(Nav2 본체 미사용), `web_video_server`
- **Vision & AI:** Python, OpenCV *(Phase 2: Ultralytics YOLO v8n/11n)*
- **Web & Data:** FastAPI, SQLite, React (Vite + TypeScript), Tailwind CSS

---

## 6. 4인 역할 분배 및 작업 디렉터리 (GPU 노트북 2대 기준)

| 담당자 | 역할 | 할당 장비 | 작업 디렉터리 | 1차 MVP 핵심 역할 | 2·3차 고도화 확장 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **전원 (공통)** | 문서 · 계약 | 공통 | `docs/` | `INTERFACE_SPEC.md` 동결, 3-PC 유선 LAN·DDS 연동 | 통합 테스트, 트러블슈팅, 예외처리, 시연·발표 |
| **유성민 (A)** | 시뮬레이션 | GPU 노트북 1 (PC A) | `isaac_sim/` | 오픈소스 RL 보행 구동, 평지·나무·고열 USD 씬, OmniGraph Bridge, 2D 탑뷰 맵·`rosbag2` 배포 | 산악 험지, 주변 에셋 온도 라벨링, Spot Arm 갈퀴 굴착·장애물 예외 처리, Phase 5 험지 RL, 3차 물 분사(`SprayController`·`WaterSpray`) |
| **송세진 (B)** | 비전 · 탐지 | 일반 노트북 | `ros2_ws/src/ember_vision/` | `thermal_sim_node`, `hotspot_detector_node`(OpenCV+3D 좌표), 스냅샷 캡처, `web_video_server` | 2단계 지중/노출 탐지, `vision_spec_adapter_node`, YOLO 파인튜닝, 동적 알고리즘 전환, 3차 진압 냉각·`AFTER_SUPPRESS` 재검증 |
| **이소은 (C)** | 주행 · 통합 | GPU 노트북 2 (PC B) | `ros2_ws/src/ember_navigation/`<br>`ros2_ws/src/ember_mission/` | `depth_avoid_nav_node` 사방 Depth 국소 회피 + `/follow_waypoints`, 단순 `mission_manager`, PC B 통합 Launch | `APPROACH·EXCAVATE·VERIFY·SPRAY` FSM, `excavate_ember_server`, `NavigateToPose` 정밀 정렬, 3차 재분사·진압 보고 |
| **나연수 (D)** | 웹 · 브리지 | 개인 PC | `ros2_ws/src/ember_bridge/`<br>`web/backend/`<br>`web/frontend/` | 간단 FastAPI(REST/WS), SQLite + 로컬 스토리지, React UI, `api_bridge_node` + Mock 스크립트 | TSP·ㄹ자 경로 추천, 알고리즘 전환 UI, 굴착 전/후·진압 후 스냅샷 뷰어, 3차 진압 상태 동기화 |

---

## 7. 디렉터리 구조

```text
.
├── run_standalone.sh               # [PC A] 2차 Standalone 통합 실행 스크립트
├── run_standalone_v3.sh            # [PC A] 3차(V3 소화 포함) Standalone 통합 실행 스크립트
├── docs/                           # [공통] 기획·명세·통합 가이드 및 다이어그램
│   ├── PRD.md                      # 제품 요구사항 정의서
│   ├── INTERFACE_SPEC.md           # 4인 공통 ROS 2 / REST / WS / DB 인터페이스 명세서 (v1.6)
│   ├── FINAL_SYSTEM_GUIDE.md       # 전체 시스템 아키텍처·6대 핵심 기능 완벽 이해 가이드
│   ├── PHASE2_INTEGRATION_GUIDE.md # 2차 3-PC 통합 실행 가이드
│   ├── PHASE3_INTEGRATION_GUIDE.md # 3차(물 분사 소화 포함) 3-PC 통합 실행 가이드
│   ├── EXCAVATION_ROS2_GUIDE.md    # 굴착 ROS 2 제어 가이드
│   └── images/                     # 1·2·3차 아키텍처, 기능 플로우, 개발 일정 타임라인 이미지
├── isaac_sim/                      # [유성민] V3 통합 실행기, RL 추론·굴착·물 분사 브리지, 센서·탑뷰 런타임, 필수 에셋/체크포인트
├── ros2_ws/
│   ├── pc_b_bringup.launch.py      # [이소은] PC B 전체 노드 일괄 실행 Launch
│   └── src/
│       ├── ember_interfaces/       # [공통] ExcavateEmber.action, CaptureVerify.srv
│       ├── ember_vision/           # [송세진] thermal_sim, hotspot_detector, inspection, vision_spec_adapter
│       ├── ember_navigation/       # [이소은] depth_avoid_nav_node (사방 Depth 회피 + 정밀 정렬)
│       ├── ember_mission/          # [이소은] mission_manager (6단계 FSM), excavate_ember_server
│       └── ember_bridge/           # [나연수] api_bridge_node
└── web/
    ├── backend/                    # [나연수] FastAPI, SQLite, 로컬 스냅샷 저장소, mock_bridge.py
    └── frontend/                   # [나연수] React (Vite + TypeScript + Tailwind CSS)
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

## 9. 2·3차 통합 실행 명령어

> 3차(물 분사 소화 포함) 전체 점검·트러블슈팅은 [docs/PHASE3_INTEGRATION_GUIDE.md](docs/PHASE3_INTEGRATION_GUIDE.md)를 참고하세요.

### PC A:

기존 Isaac Sim(GUI)을 종료한 뒤 저장소 루트에서 실행합니다. (`run_standalone_v3.sh` / `run_standalone.sh`가 Isaac Python, CUDA, ROS 2 Jazzy, `ROS_DOMAIN_ID=116` 환경을 자동 설정합니다.)

```bash
cd ~/Fire_Digger   # (또는 작업 디렉터리, 예: ~/workspace/Fire_Digger)

# 3차 통합 (물 분사 소화 진압 포함 — 권장)
./run_standalone_v3.sh --check   # 사전 점검
./run_standalone_v3.sh           # 실행 (상세 로그는 --debug)

# 2차 통합 (굴착 전용)
./run_standalone.sh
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

# 3차 통합 (V3 7개 열원 파일 지정)
ros2 launch pc_b_bringup.launch.py web_ip:=<WEB_IP> \
  ground_truth_file:=$(pwd)/src/ember_vision/config/embers_gt_v3.json

# 2차 통합 (기본 embers_gt.json 사용)
ros2 launch pc_b_bringup.launch.py web_ip:=<WEB_IP>
```

### 웹 PC:

> 3-PC 환경에서는 `web/frontend/.env`에 `VITE_API_BASE_URL=http://<WEB_IP>:8000`과 `VITE_MJPEG_BASE_URL=http://<PC_B_IP>:8080`을 설정해야 실시간 MJPEG 영상이 PC B로 연결됩니다.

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
