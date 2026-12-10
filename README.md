# Fire_Digger

### 산불 지중 잔불 탐지·굴착 4족 보행 로봇 시스템

**NVIDIA Isaac Sim + ROS 2 Jazzy + Nav2 + FastAPI + Next.js** 기반의 3-PC 유선 LAN 분산 자율 순찰 및 잔불 관제 시스템입니다.
오픈소스를 최대한 활용해 빠르게 검증하는 **1차 MVP(평지 자율주행·지상 고열 탐지)**와, 실제 산불 현장 시나리오를 구현하는 **2차 고도화(험지 RL·지중 잔불 굴착·동적 알고리즘 전환)**의 2단계로 개발합니다.

---

## 1. 2단계 개발 로드맵

| 구분                 | 1차 MVP (핵심 파이프라인 검증)                                                                 | 2차 고도화 (실전 시나리오 확장)                                                                                 |
| :------------------- | :--------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- |
| **지형 및 씬** | 평지 + 나무 장애물 + **지상 노출 고열 라벨**                                             | **산악 험지** + **열원 근처 에셋 온도 라벨 변화** 기반 지중 잔불 (2단계 라벨)                       |
| **보행 제어**  | 공식 오픈소스 RL 보행 정책 (Unitree Go2 / Spot)                                                | **Isaac Lab PPO 험지 RL 파인튜닝**                                                                        |
| **주행·회피** | Ground-Truth `/odom`·`/tf` + **Nav2 오픈소스** (`FollowWaypoints`, Local Costmap) | Nav2 순찰 + 의심 지점 정밀 접근(`NavigateToPose`)                                                             |
| **잔불 탐지**  | OpenCV 컨투어 기반 노출 고열 탐지 + 3D 좌표 산출                                               | 1차(주변 에셋 온도 변화) → 2차(굴착 후 노출 재검증), **프론트엔드 탐지 알고리즘 동적 전환(OpenCV/YOLO)** |
| **굴착 동작**  | 생략 *(탐지 및 관제 연동 집중)*                                                              | 본체 전면 갈퀴·블레이드 `/excavate_ember` Action 토양 굴착                                                   |
| **웹 관제 UI** | 2D 맵 클릭 경로 지정, 로봇 위치·열원 마커, 듀얼 MJPEG 영상, 로그                              | **TSP 최단 경로 / ㄹ자 커버리지 경로 추천**, 알고리즘 전환 UI, **굴착 전/후 스냅샷 비교**           |

---

## 2. 3-PC 유선 LAN 분산 아키텍처

| 장비               | OS / 환경                         | 아키텍처 계층 및 주요 역할                                                                                                                                                                                                                                                                                                |
| :----------------- | :-------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **GPU PC A** | Ubuntu 24.04Isaac Sim             | • USD 시뮬레이션 씬, 오픈소스 RL 보행 정책 *(2차: 험지 RL, `/excavate_ember` Action)*• OmniGraph ROS 2 Bridge (`/camera/rgb`, `/camera/depth`, `/camera/semantic`, `/camera/camera_info`, `/odom`, `/tf`, `/clock` @ `640×480`, `10~15Hz`, `BEST_EFFORT`)                                      |
| **GPU PC B** | Ubuntu 24.04ROS 2 Jazzy(Fast DDS) | • `thermal_sim_node` (가상 열화상 생성), `hotspot_detector_node` (탐지 + Depth/TF 3D 좌표·중복 제거)• `depthimage_to_laserscan` + **Nav2** (`FollowWaypoints`, Local Costmap, `use_sim_time:=true`)• `mission_manager_node` (FSM), `web_video_server` (HTTP MJPEG), `api_bridge_node` (WS/REST) |
| **개인 PC**  | OS 무관(ROS 2 미설치)             | • **Backend (FastAPI):** REST API, WebSocket 브로커 *(2차: TSP·ㄹ자 경로 추천)*• **DB & Storage:** SQLite DB + 로컬 이미지 저장소 *(외부망 없이 단독 시연)*• **Frontend (Next.js TS + Tailwind CSS):** 2D 탑뷰 맵 관제 대시보드                                                                 |

<!-- 생성한 아키텍처 다이어그램 경로 연결 -->

- 1차 MVP 아키텍처: `docs/images/architecture_phase1.png`
- 2차 고도화 아키텍처: `docs/images/architecture_phase2.png`

---

## 3. 구간별 통신 프로토콜 (총 4종)

| 구간                                      | 프로토콜                                    | 주요 데이터 및 역할                                                                                                       |
| :---------------------------------------- | :------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------ |
| **GPU PC A ↔ GPU PC B**            | **Fast DDS** (`rmw_fastrtps_cpp`)   | 센서 토픽(`/camera/*`, `/odom`, `/tf`, `/clock`) ↔ 주행 명령(`/cmd_vel`) *(2차: `/excavate_ember` Action)* |
| **GPU PC B → Frontend**            | **HTTP MJPEG** (`web_video_server`) | RGB + 가상 열화상 듀얼 영상 브라우저 직통 스트리밍                                                                        |
| **GPU PC B ↔ Backend ↔ Frontend** | **WebSocket**                         | 로봇 실시간 위치, 미션 FSM 상태, 확정 웨이포인트 명령, 신규 마커 알림 *(2차: 탐지 알고리즘 전환)*                       |
| **Frontend·PC B ↔ Backend**       | **REST API (HTTP)**                   | 미션 생성(`POST`), 이력·스냅샷 조회(`GET`), 탐지 스냅샷·3D 좌표 저장(`POST`) *(2차: TSP·ㄹ자 경로 계산)*       |

---

## 4. 기능 플로우

### 1차 MVP (6단계)

1. **시뮬레이션 시작 (PC A):** 평지·나무 장애물·지상 고열 라벨 스폰 + 오픈소스 RL 보행 초기화
2. **순찰 경로 지정 및 전송 (개인 PC):** 간단 웹 UI에서 목표 지점 지정 → REST 미션 생성·WS 전송
3. **Nav2 자율주행 순찰 및 센서 송신 (PC A & B):** Nav2 장애물 회피 주행 + 센서·TF 발행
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
- **Robotics:** ROS 2 Jazzy, Fast DDS, Nav2, `depthimage_to_laserscan`, `web_video_server`
- **Vision & AI:** Python, OpenCV *(Phase 2: Ultralytics YOLO v8n/11n)*
- **Web & Data:** FastAPI, SQLite, Next.js (TypeScript), Tailwind CSS

---

## 6. 4인 역할 분배 (1차 MVP · GPU 노트북 2대 기준)

| 담당                     | 할당 장비           | 1차 MVP 핵심 역할                                                                                      | 2차 고도화 확장                                               |
| :----------------------- | :------------------ | :----------------------------------------------------------------------------------------------------- | :------------------------------------------------------------ |
| **A (시뮬레이션)** | GPU 노트북 1 (PC A) | 오픈소스 RL 보행 구동, 평지·나무·고열 USD 씬, OmniGraph Bridge, 2D 탑뷰 맵·`rosbag2` 배포         | 산악 험지, 주변 에셋 온도 라벨링, 갈퀴 굴착 물리, 험지 RL     |
| **B (비전·탐지)** | 일반 노트북         | `thermal_sim_node`, `hotspot_detector_node`(OpenCV+3D 좌표), 스냅샷 캡처, `web_video_server`     | 2단계 지중/노출 탐지, YOLO 파인튜닝, 동적 알고리즘 전환       |
| **C (Nav2·통합)** | GPU 노트북 2 (PC B) | `depthimage_to_laserscan`, Nav2 오픈소스 주행·회피 튜닝, 단순 `mission_manager`, PC B 통합 Launch | `APPROACH·EXCAVATE·VERIFY` FSM, `NavigateToPose` 연동   |
| **D (웹·브리지)** | 개인 PC             | 간단 FastAPI(REST/WS), SQLite + 로컬 스토리지, Next.js UI, `api_bridge_node` + Mock 스크립트         | TSP·ㄹ자 경로 추천, 알고리즘 전환 UI, 굴착 전/후 스냅샷 뷰어 |

---

## 7. 권장 디렉터리 구조

```text
.
├── docs/
│   ├── PRD.md                  # 제품 요구사항 정의서
│   ├── INTERFACE_SPEC.md       # 4인 공통 ROS 2 / REST / WS / DB 인터페이스 명세서
│   └── images/                 # 아키텍처 및 기능 플로우 다이어그램
├── isaac_sim/                  # [A] USD 씬, OmniGraph 설정, 보행 실행 스크립트, 2D 탑뷰 맵
├── ros2_ws/src/
│   ├── ember_vision/           # [B] thermal_sim_node, hotspot_detector_node
│   ├── ember_navigation/       # [C] nav2_params.yaml, depthimage_to_laserscan, launch
│   ├── ember_mission/          # [C] mission_manager_node
│   └── ember_bridge/           # [D] api_bridge_node
└── web/
    ├── backend/                # [D] FastAPI, SQLite, 로컬 스냅샷 저장소, mock_bridge.py
    └── frontend/               # [D] Next.js (TypeScript + Tailwind CSS)
```
