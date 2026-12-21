# 🔥 [두산로보틱스 ROKEY 10기 / 협동-3 / A-3조(Team A3E · 팀 에이스)] <br/> 🤖 Fire_Digger

<div align="center">
  <img src="https://raw.githubusercontent.com/I-Am-Na/Fire_Digger/main/docs/images/hero_banner.png" alt="Fire_Digger Hero Banner" width="100%"/>
</div>

<br/>

### 산불 지중 잔불 탐지 · 굴착 · 소화 4족 보행 로봇 관제 시스템

**NVIDIA Isaac Sim + ROS 2 Jazzy + FastAPI + React (Vite)** 기반의 3-PC 유선 LAN 분산 자율 순찰 및 잔불 진압 관제 시스템입니다.  
**1차 MVP(평지 자율주행·노출 열원 탐지)** → **2차 고도화(험지 RL·지중 잔불 굴착·동적 알고리즘 전환)** → **3차 고도화(물 분사 소화 진압·온도 재검증·관제 UI 진압 연동)**까지 완주했습니다.

---

## 🛠️ SKILLS

![NVIDIA Isaac Sim](https://img.shields.io/badge/Isaac_Sim-5.1-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.3.2-76B900?style=flat-square&logo=nvidia&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?style=flat-square&logo=ros&logoColor=white)
![Fast DDS](https://img.shields.io/badge/Fast_DDS-rmw__fastrtps-22314E?style=flat-square)
![Ubuntu](https://img.shields.io/badge/Ubuntu-24.04_LTS-E95420?style=flat-square&logo=ubuntu&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-PPO_RL-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Thermal_Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![YOLOv8/11](https://img.shields.io/badge/YOLO-Ultralytics-111F68?style=flat-square&logo=yolo&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Local_DB-003B57?style=flat-square&logo=sqlite&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?style=flat-square&logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-Frontend-646CFF?style=flat-square&logo=vite&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=flat-square&logo=tailwindcss&logoColor=white)

> **📂 브랜치 및 관련 저장소 안내**
> - **`main` 브랜치:** 최종 V3 통합 실행에 필요한 핵심 코드 · 에셋 · 문서 중심으로 깔끔하게 유지합니다.
> - **`archive/legacy` (현재 브랜치):** 개발 과정의 실험 스크립트, 구버전 씬, 세만틱 테스트 스크린샷, RL 학습 영상 등 전체 실험 부산물을 보존하고 있습니다.
> - **[`A3E-Spot-RL`](https://github.com/I-Am-Na/A3E-Spot-RL):** 험지 · 가변 하중 대응 Spot RL 보행 정책의 Isaac Lab 5단계 커리큘럼 학습 파이프라인, 평가 리포트 및 모니터링 대시보드 전용 저장소입니다.

---

## 🎬 시연 영상 (Demo Video)

> **3차 통합 풀사이클 시연:** 산악 험지 RL 자율 순찰 → 지중 잔불 의심 탐지 → 7-DOF 팔·갈퀴 굴착 → 물 분사 소화 진압 → 열화상 온도 재검증

<div align="center">
  <img src="https://raw.githubusercontent.com/I-Am-Na/Fire_Digger/main/docs/images/3%EC%B0%A8%ED%86%B5%ED%95%A9%EC%B5%9C%EC%A2%85%EC%84%B1%EA%B3%B5.gif" alt="Fire Digger 굴착부터 소화까지 시퀀스 시연" width="100%"/>
  <br/>
  <sub>Isaac Sim 3인칭·상공 듀얼 뷰포트 + 실시간 RGB/Semantic/열화상 + 굴착·소화 브리지 로그</sub>
</div>

<br/>

[![Fire Digger 60초 시연 영상 보기](https://img.shields.io/badge/▶_최종_시연_영상_보기_(60s_MP4)-E53935?style=for-the-badge&logo=youtube&logoColor=white)](https://github.com/I-Am-Na/Fire_Digger/blob/main/docs/videos/Fire_Digger_Rescue_RL_60s.mp4)

- 풀버전 영상: [docs/videos/Fire_Digger_Rescue_RL_60s.mp4](https://github.com/I-Am-Na/Fire_Digger/blob/main/docs/videos/Fire_Digger_Rescue_RL_60s.mp4) *(클릭하면 GitHub에서 바로 재생·다운로드할 수 있습니다)*

---

## 🚒 1. 프로젝트 소개 및 주요 기능

```text
산불 진화 후 산악 험지에 남아 재발화 위험을 일으키는 '지중 잔불'을
4족 보행 로봇(Spot)이 자율 순찰로 탐지 → 7-DOF 로봇팔 갈퀴로 굴착·노출 → 물 분사로 소화 진압 → 열화상 온도 재검증까지 수행하고,
원격 웹 대시보드에서 실시간 관제·기록하는 분산 로보틱스 시스템입니다.
```

### 🔥 핵심 기술 포인트

| 영역 | 핵심 구현 및 정량 성과 |
| :--- | :--- |
| 🦾 **5단계 커리큘럼 험지 RL 보행** | Isaac Lab PPO 기반 5단계 자동 게이트 커리큘럼 학습(`curriculum_phase5_best.pt`). 소화 키트 탑재 대비 **가변 질량 `U(+2, +4) kg` · CoM DR**을 단일 정책에 반영해 평활화 산지 맵(돌·통나무 ≤ 30 cm + 낙엽)에서 **생존율 95.7% · 선속도 오차 0.095 m/s** 달성 *(200 Hz 물리 / 50 Hz 추론)*. |
| 🌡️ **2단계 지중 잔불 탐지 & 동적 전환** | 1차(주변 에셋 온도 확산·연기 의심 탐지 `suspect`) → 2차(굴착 후 노출 열원 재검증 `confirmed`). 관제 UI에서 **OpenCV ↔ YOLO(Ultralytics)** 탐지 알고리즘을 런타임 중 무중단 전환. |
| ⛏️ **7-DOF Spot Arm 갈퀴 굴착** | 팔 끝단 볼트 체결형 갈퀴(Bolt-on Rake)로 `/excavate_ember` Action 수행. 힘 기반 접지 고정 + **본체 저속 후진 2단계 긁기(표층 낙엽 0.05 m / 부엽토 0.15 m)** 및 `/spot/back/depth` 후방 장애물 안전 중단 지원. |
| 🧯 **자동 조준 물 분사 & 진압 재검증** | 굴착·확정(`VERIFY`)된 잔불을 `/spray/command`로 자동 조준·물 분사(`SPRAY`, 6초) 후 `AFTER_SUPPRESS` 열화상 온도를 재측정(`100°C` 미만이면 `SUPPRESSED`, 미진압 시 1회 재분사 후 미달이면 `MANUAL_REQUIRED` 보고). |
| 🚨 **3-PC 실시간 관제 웹 대시보드** | 2D 탑뷰 맵 클릭 경로 지정 + **TSP 최단 경로 / ㄹ자 커버리지 경로 자동 추천**, 실시간 로봇 위치·6단계 FSM 상태, RGB/열화상 듀얼 MJPEG 스트리밍, **굴착 전·후 및 진압 후 스냅샷 비교 뷰어** 제공. |

### 🖥️ 실시간 웹 관제 대시보드 & 굴착 전·후 스냅샷 비교

<div align="center">
  <img src="https://raw.githubusercontent.com/I-Am-Na/Fire_Digger/main/docs/images/web_dashboard.jpg" alt="Fire Digger 웹 관제 대시보드" width="100%"/>
  <br/>
  <sub>2D 탑뷰 관제 맵 · 경로 최적화 · 의심/확정 마커 · 전방 RGB & 가상 열화상(INFERNO) 듀얼 MJPEG 스트리밍</sub>
</div>

<br/>

<div align="center">
  <img src="https://raw.githubusercontent.com/I-Am-Na/Fire_Digger/main/docs/images/ember_before_after.jpg" alt="굴착 전후 RGB 및 열화상 스냅샷 비교 모달" width="72%"/>
  <br/>
  <sub>확정 열원 상세 모달 — BEFORE(굴착 전 1차 의심 구역) vs AFTER(굴착 후 잔불 노출 확정) RGB · 열화상 비교</sub>
</div>

<details>
<summary>📋 단계별 개발 로드맵 (1차 MVP → 2차 고도화 → 3차 소화 진압 완료)</summary>

| 구분 | 1차 MVP (핵심 파이프라인 검증) | 2차 고도화 (험지 RL · 굴착) | 3차 고도화 (물 분사 소화 · 최종 V3) |
| :--- | :--- | :--- | :--- |
| **지형 및 씬** | 평지 + 나무 + 지상 노출 고열 | 산악 험지 + 지중 잔불(2단계 라벨) + 장애물 | V3 7개 열원 세션 관리 + Flow 물 분사 이펙트 |
| **보행 제어** | 오픈소스 RL 평지 보행 | **Phase 5 험지 RL (`curriculum_phase5_best.pt`)** | +3.0 kg 소화 키트 하중 대응 단일 정책 배포 |
| **주행·회피** | 사방 Depth 국소 회피 (`/follow_waypoints`) | 의심 지점 정면 0.48 m 정밀 접근 (`/navigate_to_pose`) | 경사지 후방 안전 중단 + 굴착·분사 자세 연동 |
| **탐지·검증** | OpenCV 노출 고열 + 3D 좌표 | 2단계 탐지 + **OpenCV ↔ YOLO 동적 전환** | **`AFTER_SUPPRESS` 냉각·온도 재검증(< 100°C)** |
| **굴착·소화** | 생략 | **Spot Arm 갈퀴 2단계 굴착 (`/excavate_ember`)** | **자동 조준 물 분사 (`SPRAY`, 6초) + 1회 재분사** |
| **웹 관제 UI** | 2D 맵 경로, 듀얼 MJPEG, 로그 | **TSP / ㄹ자 경로 추천**, 굴착 전/후 스냅샷 | **진압 상태(`SUPPRESSED`/`MANUAL_REQUIRED`) 연동** |

</details>

---

## 🤖 2. 시스템 설계 및 기능 플로우

### 🏗️ 최종 시스템 아키텍처

<div align="center">
  <img src="docs/images/3차_시스템_아키텍처.png" alt="3차 최종 시스템 아키텍처" width="100%"/>
</div>

| 장비 | OS / 환경 | 아키텍처 계층 및 주요 역할 |
| :--- | :--- | :--- |
| **GPU PC A** | Ubuntu 24.04 · Isaac Sim 5.1 | • 산악 험지 USD 씬(`Smooth_Trees.usda`), Phase 5 험지 RL 보행 정책, 굴착 팔·갈퀴 및 물 분사 브리지(`/excavate/arm_*`, `/spray/*`)<br>• OmniGraph ROS 2 Bridge (`/camera/{rgb,depth,semantic,camera_info}`, `/spot/<name>/{depth,camera_info}`, `/odom`, `/clock` = `BEST_EFFORT`; `/camera/semantic_labels`, `/tf`, `/tf_static` = `RELIABLE`) |
| **GPU PC B** | Ubuntu 24.04 · ROS 2 Jazzy (Fast DDS) | • `ember_vision`: `thermal_sim_node`, `hotspot_detector_node`, `inspection_node`, `vision_spec_adapter_node`, `web_video_server` (HTTP MJPEG)<br>• `ember_navigation`: `depth_avoid_nav_node` (사방 Depth 국소 회피 + `/follow_waypoints`·`/navigate_to_pose`, `use_sim_time:=true`)<br>• `ember_mission`: `mission_manager` (6단계 FSM, `SPRAY` 포함), `excavate_ember_server` (굴착 Action 서버)<br>• `ember_bridge`: `api_bridge_node` (WS/REST) |
| **웹 PC (개인 PC)** | OS 무관 (ROS 2 미설치) | • **Backend (FastAPI):** REST API, WebSocket 브로커, TSP·ㄹ자 경로 추천, 진압 보고 처리<br>• **DB & Storage:** SQLite DB + 로컬 스냅샷 저장소 *(외부망 없이 유선 LAN 단독 시연)*<br>• **Frontend (React + Vite TS + Tailwind CSS):** 2D 탑뷰 맵 관제 대시보드 (굴착·진압 마커 및 스냅샷 뷰어) |

#### 📡 구간별 통신 프로토콜 (총 4종)

| 구간 | 프로토콜 | 주요 데이터 및 역할 |
| :--- | :--- | :--- |
| **GPU PC A ↔ GPU PC B** | **Fast DDS** (`rmw_fastrtps_cpp`) | 센서(`/camera/*`, `/spot/<name>/{depth,camera_info}`, `/odom`, `/tf`, `/tf_static`, `/clock`) ↔ 제어(`/cmd_vel`, `/excavate/arm_*`, `/spray/*`) |
| **GPU PC B → Frontend** | **HTTP MJPEG** (`web_video_server`) | RGB + 가상 열화상 듀얼 영상 브라우저 직통 스트리밍 (`:8080`) |
| **GPU PC B ↔ Backend ↔ Frontend** | **WebSocket** | 로봇 실시간 위치, 미션 FSM 상태(`SPRAY` 포함), 웨이포인트 명령, 의심/확정/진압 알림(`suspect_detected`, `ember_recorded`, `ember_confirmed`, `ember_suppression`), 알고리즘 전환 |
| **Frontend · PC B ↔ Backend** | **REST API (HTTP)** | 미션 생성·조회·초기화(`/api/missions`), 열원·진압 업로드(`POST /api/embers`, `POST /api/embers/suppression`), 동적 맵(`GET/POST /api/map`), 경로 추천(`/api/path/*`), 알고리즘 전환(`/api/vision/algorithm`) |

---

### 🔄 최종 기능 플로우 (10단계 · 소화 진압 및 분기 포함)

<div align="center">
  <img src="docs/images/3차_기능플로우.png" alt="3차 최종 기능 플로우" width="100%"/>
</div>

1. 산악 험지·지중 잔불·연기 스폰 + Phase 5 RL 보행 & 탑뷰 맵 자동 업로드
2. 웹 관제 UI에서 TSP/ㄹ자 경로 생성 + OpenCV/YOLO 탐지 알고리즘 선택
3. 험지 자율 순찰 및 센서 스트리밍
4. 1차 지중 잔불 의심 구역 감지(`suspect`)
5. 정면 `0.48 m` 정밀 접근 및 `/excavate_ember` 토양 굴착(최대 3회)
6. 정면 `1.50 m` 후퇴 관측 및 노출 잔불 확정(`confirmed`)
7. **물 분사 소화 진압(`SPRAY`, 6초)**
8. **진압 재검증(`AFTER_SUPPRESS`) 및 미진압 시 1회 재분사 / `MANUAL_REQUIRED` 판정**
9. 관제 DB 저장 및 UI 마커·전후 스냅샷 시각화
10. 잔여 경로 순찰 재개 및 미션 완료(`IDLE`)

<details>
<summary>🖼️ 단계별 이전 아키텍처 및 플로우 참고 이미지</summary>

- **아키텍처:** [1차 MVP](docs/images/1차_시스템_아키텍처.png) · [2차 고도화](docs/images/2차_시스템_아키텍처.png) · [이전 통합본](docs/images/최종_시스템_아키텍처.jpg)
- **기능 플로우:** [1차 MVP](docs/images/1차_기능플로우.png) · [2차 고도화](docs/images/2차_기능플로우.png) · [이전 통합본](docs/images/최종_기능플로우.jpg) · [웹 FSM 플로우](docs/images/web_fsm_flow.png)

</details>

---

## 🛰️ 3. 개발 환경 및 사용 장비 (Environment & Hardware Setup)

### 💻 개발 환경 (Environment)
- **OS:** Ubuntu 24.04 LTS (Noble Numbat) *(PC A · PC B)* / Windows · Linux *(웹 PC)*
- **Middleware:** ROS 2 Jazzy Jalisco · Fast DDS (`rmw_fastrtps_cpp`, `ROS_DOMAIN_ID=116`)
- **Simulator & RL:** NVIDIA Isaac Sim 5.1 · NVIDIA Isaac Lab 2.3.2
- **Languages:** Python 3.12 *(시스템 ROS 2 / Backend)* · Python 3.11 *(Isaac Sim Kit 내장)* · TypeScript *(Frontend)*
- **Key Libraries:** `rclpy`, `cv_bridge`, `ultralytics`, `opencv-python`, `numpy`, `fastapi`, `uvicorn`, `react`, `vite`

### ⚙️ 사용 장비 (Hardware Setup)

| 구분 | 장비 사양 (CPU / GPU / RAM) | 용도 |
| :--- | :--- | :--- |
| **GPU PC A** | Intel Core Ultra 9 275HX · NVIDIA GeForce RTX 5080 Laptop GPU · RAM 64 GB | Isaac Sim 5.1 험지 물리 시뮬레이션, Phase 5 RL 보행, 굴착·물 분사, 센서 발행 |
| **GPU PC B** | Intel Core Ultra 9 275HX · NVIDIA GeForce RTX 5080 Laptop GPU · RAM 64 GB | ROS 2 Jazzy 비전(OpenCV/YOLO), 사방 Depth 회피 주행, 미션 FSM, 굴착 서버, 브리지 |
| **웹 PC** | 일반 문서 작업용 노트북 (ROS 2 미설치) | FastAPI 백엔드, SQLite DB, React 2D 탑뷰 관제 대시보드 |
| **네트워크** | 3-PC 유선 LAN (동일 서브넷, `ROS_DOMAIN_ID=116`) | PC A ↔ PC B Fast DDS 통신, PC B ↔ 웹 PC REST/WS/MJPEG 통신 |

### 🤖 시뮬레이션 로봇 및 센서 구성

| Component | Model / Type | Topic / Spec |
| :--- | :--- | :--- |
| **Robot** | Boston Dynamics Spot (12-DOF) + 7-DOF Spot Arm + Bolt-on Rake + WaterSpray 소화 키트 | `/cmd_vel`, `/excavate/arm_command`, `/excavate/arm_status`, `/spray/command`, `/spray/status` |
| **Front Camera** | RGB · Depth · Semantic Camera (`camera_optical_frame`) | `/camera/rgb` (`rgb8`), `/camera/depth` (`32FC1`, m), `/camera/semantic` (`32SC1`), `/camera/camera_info` (`640×480 @ 10~15 Hz`) |
| **4-Way Depth** | 전 · 후 · 좌 · 우 장애물 회피 Depth 센서 | `/spot/{front,back,left,right}/depth`, `/spot/{front,back,left,right}/camera_info` |
| **Odom & TF** | Ground-Truth Odometry · Transform · Sim Clock | `/odom`, `/tf`, `/tf_static`, `/clock` (`use_sim_time:=true`) |

<div align="center">
  <img src="isaac_sim/rl/.assets/suppression/preview.png" alt="Spot 7-DOF 팔 갈퀴 및 소화 키트 구성 프리뷰" width="85%"/>
  <br/>
  <sub>Spot 본체 탑재 7-DOF 팔·4발 갈퀴 및 물 분사 소화 키트(물탱크·호스·분사 노즐) 자세별 구성</sub>
</div>

---

## 📦 4. 의존성 설치 (Installation)

### 1. GPU PC B — ROS 2 패키지 · Python 라이브러리 · 워크스페이스 빌드

```bash
# ROS 2 Jazzy 필수 패키지 설치
sudo apt update
sudo apt install -y \
  ros-jazzy-rmw-fastrtps-cpp \
  ros-jazzy-cv-bridge \
  ros-jazzy-nav2-msgs \
  ros-jazzy-tf2-ros \
  ros-jazzy-web-video-server \
  python3-opencv python3-numpy python3-yaml

# 비전(YOLO) 및 웹 브리지 Python 의존성
pip install ultralytics websockets requests

# ROS 2 워크스페이스 빌드
cd ~/Fire_Digger/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

### 2. 웹 PC — Backend (`requirements.txt`) & Frontend

```bash
# Backend Python 의존성 (web/backend/requirements.txt)
cd ~/Fire_Digger/web/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Frontend Node.js 의존성
cd ~/Fire_Digger/web/frontend
npm install
```

### 3. GPU PC A — Isaac Sim 5.1

- `~/isaacsim` 경로에 **NVIDIA Isaac Sim 5.1** 및 내장 `isaacsim.ros2.bridge`(Jazzy), `omni.flowusd` 확장이 설치되어 있어야 합니다.
- 별도 ROS 2 워크스페이스 소싱 없이 저장소 루트의 `./run_standalone_v3.sh`가 Kit Python 3.11 · CUDA · Fast DDS(`ROS_DOMAIN_ID=116`) 환경을 자동 구성합니다.
- 맵 에셋 배치 및 상세 준비 절차는 [docs/PHASE3_INTEGRATION_GUIDE.md](docs/PHASE3_INTEGRATION_GUIDE.md)를 참고하세요.

---

## 🚀 5. 실행 순서 (How to Run)

> 권장 기동 순서는 **① 웹 PC → ② PC A → ③ PC B** 입니다. 웹 서버를 먼저 실행해 두면 PC A 기동 시 촬영된 2D 탑뷰 맵이 자동으로 업로드됩니다.  
> 3차(물 분사 소화 포함) 상세 점검 및 트러블슈팅은 [docs/PHASE3_INTEGRATION_GUIDE.md](docs/PHASE3_INTEGRATION_GUIDE.md)를 참고하세요.

### 1️⃣ 웹 PC 실행 (Backend → Frontend)

> 3-PC 유선 LAN 환경에서는 `web/frontend/.env`에 `VITE_API_BASE_URL=http://<WEB_IP>:8000`과 `VITE_MJPEG_BASE_URL=http://<PC_B_IP>:8080`을 설정해야 실시간 MJPEG 영상이 PC B로 연결됩니다.

```bash
# 터미널 1 · Backend
cd ~/Fire_Digger/web/backend
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

```bash
# 터미널 2 · Frontend
cd ~/Fire_Digger/web/frontend
npm run dev
```

### 2️⃣ GPU PC A 실행 (Isaac Sim 5.1 Standalone)

기존 Isaac Sim(GUI)을 종료한 뒤 저장소 루트에서 실행합니다.

```bash
cd ~/Fire_Digger   # (또는 PC A 작업 경로)
export FIRE_DIGGER_WEB_API_URL=http://<WEB_IP>:8000

# 3차 통합 (물 분사 소화 진압 포함 — 권장)
./run_standalone_v3.sh --check   # 사전 점검 (맵·소화 키트·Flow·열원 7개 확인)
./run_standalone_v3.sh --debug   # 실행

# 2차 통합 (굴착 전용)
./run_standalone.sh
```

<details>
<summary>⚙️ Standalone 실행 옵션 보기</summary>

| 옵션 | 기능 |
| :--- | :--- |
| *(옵션 없음)* | GUI 초기화 후 자동 Play 및 PC B 명령 대기 |
| `--check` | 앱 실행 없이 필수 파일 · 소화 키트 · Flow · 열원 사전 검사 |
| `--no-play` | 초기화 후 수동 Play 대기 |
| `--no-upload` | 탑뷰 맵을 웹 업로드 없이 로컬에만 저장 |
| `--no-thermal` | PC A 로컬 열화상 · YOLO 창 생략 *(PC B 센서 발행은 유지)* |
| `--headless` | GUI 없이 실행 (`--no-play`와 동시 사용 불가) |
| `--debug` | 경로 및 로딩 상세 로그 출력 |

</details>

### 3️⃣ GPU PC B 실행 (ROS 2 통합 Launch)

```bash
cd ~/Fire_Digger/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=116
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

# 3차 통합 (V3 7개 열원 파일 지정)
ros2 launch pc_b_bringup.launch.py web_ip:=<WEB_IP> \
  ground_truth_file:=$(pwd)/../isaac_sim/postfire_world_refined_smooth_v2_low/effects_litter/embers_gt_v3.json

# 2차 통합 (기본 embers_gt.json 8개 사용)
ros2 launch pc_b_bringup.launch.py web_ip:=<WEB_IP>
```

> **참고:** 저장소 기본 포함 파일은 8개 열원 원본(`embers_gt.json`)이며, 3차용 7개 열원 파일(`embers_gt_v3.json`, `Ember_02` 제외)은 [docs/PHASE3_INTEGRATION_GUIDE.md](docs/PHASE3_INTEGRATION_GUIDE.md)의 안내 절차에 따라 준비합니다.

---

## 🚨 6. 주요 트러블슈팅 (Troubleshooting)

<details>
<summary>❗ 문제 1 — 평활화 산지 맵 RL 병렬 학습 시 생존율이 64% 이하로 급락</summary>

- **원인:** 평활화 산지 맵(삼각형 약 128만 개) × 4096 환경 병렬 학습 시 PhysX 기본 `collisionStackSize`(64 MB)가 넘쳐(평가 중 1,263회 오버플로우) 지면 접촉이 누락되었고, 로봇 재질의 마찰 합성(`multiply`)이 우선 적용되는 문제가 있었습니다.
- **해결:** GPU 충돌 스택 버퍼를 **512 MB**로 확대하고 지형·로봇 마찰 합성을 `average` + `make_consistent`로 통일해 충돌 넘침 0회, Phase 4 생존율 **99.0%**, Phase 5(장애물·낙엽 포함) 생존율 **95.7%** 를 달성했습니다.

</details>

<details>
<summary>❗ 문제 2 — Isaac Sim Kit Python(3.11)과 시스템 ROS 2 Python(3.12) 라이브러리 충돌</summary>

- **원인:** PC A 터미널에 시스템 ROS 2 환경변수(`PYTHONPATH`, `AMENT_PREFIX_PATH`)가 남아 있으면 Isaac Sim 5.1 내장 Python 3.11과 `rclpy`/CUDA(`cuDNN`) 바이너리가 충돌해 브리지 초기화가 실패했습니다.
- **해결:** `run_standalone_v3.sh` 진입점에서 시스템 ROS 경로를 `unset`하고 Isaac 내장 `isaacsim.ros2.bridge/jazzy`와 `libcarb.so`·`libcudnn.so.9` `LD_PRELOAD`를 자동 격리 구성해 원클릭 실행을 안정화했습니다.

</details>

<details>
<summary>❗ 문제 3 — 경사지 굴착 중 본체 밀림·전복 및 후방 장애물 충돌 위험</summary>

- **원인:** 경사면에서 갈퀴를 접지한 채 급격히 후진 견인하면 본체 피치가 무너지거나 후방 나무·바위와 충돌할 위험이 있었습니다.
- **해결:** 굴착 후진에 **소프트 스타트 속도 프로파일**과 힘 기반 접지 판정을 적용하고, `excavate_ember_server`가 `/spot/back/depth`와 `/odom`을 20 Hz로 감시해 후방 장애물 감지 시 즉시 안전 중단하도록 설계했습니다.

</details>

<details>
<summary>❗ 문제 4 — 진압 완료된 잔불을 반복 시연할 때 열화상이 낮게 유지되는 현상</summary>

- **원인:** PC A에서 `Stop`을 누르면 시뮬레이션 씬의 잔불·낙엽은 원복되지만, PC B의 `thermal_sim_node`는 메모리에 이전 진압 완료 좌표를 계속 유지하고 있었습니다.
- **해결:** PC A `Stop` 시 팔·호스·낙엽·잔불 자동 복원 검증 로직을 넣고, 반복 시연 표준 절차(PC A `Stop` → PC B 비전 노드 재시작 → PC A `Play`)를 통합 가이드에 명문화했습니다.

</details>

---

## 📂 7. 디렉터리 구조

```text
.
├── run_standalone_v3.sh            # [PC A] 3차(V3 소화 포함) Standalone 통합 실행 스크립트
├── run_standalone.sh               # [PC A] 2차 Standalone 통합 실행 스크립트
├── docs/                           # [공통] 기획 · 명세 · 통합 가이드 및 다이어그램
│   ├── PRD.md                      # 제품 요구사항 정의서
│   ├── INTERFACE_SPEC.md           # 4인 공통 ROS 2 / REST / WS / DB 인터페이스 명세서 (SSOT)
│   ├── FINAL_SYSTEM_GUIDE.md       # 전체 시스템 아키텍처 · 6대 핵심 기능 완벽 이해 가이드
│   ├── PHASE2_INTEGRATION_GUIDE.md # 2차 3-PC 통합 실행 가이드
│   ├── PHASE3_INTEGRATION_GUIDE.md # 3차(물 분사 소화 포함) 3-PC 통합 실행 가이드
│   ├── EXCAVATION_ROS2_GUIDE.md    # 굴착 ROS 2 제어 가이드
│   ├── images/                     # 최종 및 1·2·3차 아키텍처, 기능 플로우, 타임라인 이미지
│   └── videos/                     # 최종 60초 통합 시연 영상 (Fire_Digger_Rescue_RL_60s.mp4)
├── isaac_sim/                      # [PC A] V3 통합 실행기, RL 추론·굴착·물 분사 브리지, 센서 런타임, 필수 에셋/체크포인트
├── ros2_ws/
│   ├── pc_b_bringup.launch.py      # [PC B] 전체 노드 일괄 실행 Launch
│   └── src/
│       ├── ember_interfaces/       # [공통] ExcavateEmber.action, CaptureVerify.srv
│       ├── ember_vision/           # [비전] thermal_sim, hotspot_detector, inspection, vision_spec_adapter
│       ├── ember_navigation/       # [주행] depth_avoid_nav_node (사방 Depth 회피 + 정밀 정렬)
│       ├── ember_mission/          # [미션] mission_manager (6단계 FSM), excavate_ember_server
│       └── ember_bridge/           # [브리지] api_bridge_node (ROS 2 ↔ WebSocket/REST)
└── web/
    ├── backend/                    # [웹] FastAPI, SQLite, 로컬 스냅샷 저장소, requirements.txt, mock_bridge.py
    └── frontend/                   # [웹] React (Vite + TypeScript + Tailwind CSS)
```

### 📚 핵심 문서 바로가기

| 문서 | 설명 |
| :--- | :--- |
| [docs/FINAL_SYSTEM_GUIDE.md](docs/FINAL_SYSTEM_GUIDE.md) | 전체 시스템 아키텍처 및 6대 핵심 기능 완벽 이해 가이드 |
| [docs/INTERFACE_SPEC.md](docs/INTERFACE_SPEC.md) | 4인 공통 ROS 2 토픽/액션 · REST · WebSocket · SQLite 인터페이스 명세서 (SSOT) |
| [docs/PRD.md](docs/PRD.md) | 제품 요구사항 정의서 (1·2·3차 기능/비기능 요구사항) |
| [docs/PHASE3_INTEGRATION_GUIDE.md](docs/PHASE3_INTEGRATION_GUIDE.md) | 3차(물 분사 소화 포함) 3-PC 통합 실행 및 트러블슈팅 가이드 |
| [docs/PHASE2_INTEGRATION_GUIDE.md](docs/PHASE2_INTEGRATION_GUIDE.md) | 2차(험지 RL · 굴착) 3-PC 초기 설정 및 통합 실행 가이드 |
| [docs/EXCAVATION_ROS2_GUIDE.md](docs/EXCAVATION_ROS2_GUIDE.md) | 7-DOF Spot Arm 갈퀴 굴착 ROS 2 제어 상세 가이드 |

---

## 📅 8. 개발 일정 및 타임라인 (11일 · Team A3E)

| 기간 | 단계 | 핵심 목표 |
| :--- | :--- | :--- |
| **금–토 (1–2일차)** | 1차 MVP 구현 및 통합 | `INTERFACE_SPEC.md` 동결 · 3-PC LAN/DDS 셋팅, 1차 병렬 구현 후 6단계 E2E 완주 (`v1-mvp`) |
| **일–화 (3–5일차)** | 2차 고도화 구현 | 산악 험지 · 2단계 잔불 · 갈퀴 굴착 · 2차 FSM · TSP/ㄹ자 · 동적 전환 · 험지 RL/YOLO 파인튜닝 |
| **수–목 (6–7일차)** | 2차 통합 · 트러블슈팅 | 3-PC 실연동 풀사이클 검증, 예외처리 완료 및 안정화 (`v2-final`) |
| **금–토 (8–9일차)** | 3차 소화 고도화 (V3) | 물 분사 노즐 · `SPRAY` FSM · `AFTER_SUPPRESS` 온도 재검증 · `run_standalone_v3` 통합 |
| **토–일 (9–10일차)** | 리허설 및 발표 준비 | 연속 리허설, 60초 시연 영상 확보 및 최종 발표 자료(PPT) 제작 |
| **월 (11일차)** | 최종 발표 | 최종 발표 및 라이브 시연 |

<div align="center">
  <img src="https://raw.githubusercontent.com/I-Am-Na/Fire_Digger/main/docs/images/%EA%B0%9C%EB%B0%9C_%EC%9D%BC%EC%A0%95_%ED%83%80%EC%9E%84%EB%9D%BC%EC%9D%B8.png" alt="개발 일정 타임라인" width="100%"/>
</div>

---

## 👨‍🚒 9. 팀원 소개 (Team A3E · 팀 에이스)

| 담당자 | GitHub | 주요 업무 | 공동 검증 항목 |
| :---: | :---: | :--- | :--- |
| **유성민** | [@ysm0066](https://github.com/ysm0066) | 🌲 지형 · 센서 구성 및 시뮬레이션 설계 · 강화학습 도움 | 잔불 노출 및 험지 보행 |
| **송세진** | [@songsejin0403](https://github.com/songsejin0403) | 🌡️ 가상 열화상 · 연기 탐지와 좌표 계산 | 표적 좌표 및 굴착 전후 판정 |
| **이소은** | [@soeun0127](https://github.com/soeun0127) | 🦾 험지 보행 강화학습 · 회피 주행 · 미션 및 로봇 팔 제어 | 험지 보행, 정밀 접근 및 팔 회수 |
| **나연수** | [@I-Am-Na](https://github.com/I-Am-Na) | 🚨 총괄 PM · 아키텍처 설계 · 웹 관제/브리지 개발 *(로보틱스 · AI 개발 및 연동 참여)* | 3-PC 연동, 명령 · 이력 정합성 및 전 파트 통합 검증 |

---

<div align="center">

**🔥 Team A3E (팀 에이스) · Fire_Digger — 감사합니다! 🚒**

</div>
