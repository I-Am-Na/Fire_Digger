# AGENTS.md — Fire_Digger 개발 에이전트 지침

이 저장소는 4인 병렬 개발(3-PC 유선 LAN 분산 환경: GPU PC A · GPU PC B · 개인 PC)로 진행되는 **산불 지중 잔불 탐지·굴착 4족 보행 로봇 관제 시스템**입니다.

---

## 1. 작업 전 필독 문서 (SSOT)

코드를 생성하거나 수정하기 전에 반드시 아래 문서를 확인합니다.
- **인터페이스 계약 (SSOT):** `docs/INTERFACE_SPEC.md`
- **제품 요구사항:** `docs/PRD.md`
- **아키텍처 및 역할 분배:** `README.md`

---

## 2. 인터페이스 계약 3단계 변경 규칙

기능 추가와 리팩토링의 유연성을 유지하되, 팀원 간 통합 충돌(Breaking Change)만 엄격히 차단합니다.

1. **자유 변경 영역 (제한 없음)**
   - 각 노드·모듈 **내부 구현**(알고리즘 개선, 함수/클래스 분리, UI 레이아웃·스타일, 예외 처리, 로깅, 테스트·Mock 스크립트)은 자유롭게 추가·수정합니다.
2. **하위 호환 확장 (요청 시 진행 + 스펙 동기화)**
   - 사용자가 새로운 기능, 선택(optional) 필드, 신규 API/토픽 추가를 요청하면 정상 구현하되, 기존 필드는 유지하고 **작업 완료 시 `docs/INTERFACE_SPEC.md`에 반영해야 할 변경 내역을 함께 안내**합니다.
3. **Breaking Change 엄격 통제 (임의 변경 금지)**
   - 아래 항목은 다른 팀원의 코드를 즉시 깨뜨리므로 **AI가 임의로 이름 변경·삭제·타입 변경을 해서는 안 됩니다.** 변경이 필요하면 먼저 사용자에게 보고해 합의 후 `docs/INTERFACE_SPEC.md`와 함께 수정합니다.
     - ROS 2 토픽/액션/서비스 이름, 메시지/인코딩 규격, QoS 정책, TF 프레임명
     - REST 엔드포인트 경로, WS 이벤트 `type`, 필수 JSON 키 이름, Enum 문자열 값
     - SQLite 기존 테이블명·컬럼명·타입 및 스냅샷 파일명 규칙

---

## 3. 전역 기술 규약

- **ROS 2 환경:** ROS 2 Jazzy, `rmw_fastrtps_cpp` (Fast DDS), `ROS_DOMAIN_ID=116`.
- **시간 동기화:** PC B의 모든 ROS 2 노드(Nav2 포함)는 반드시 `use_sim_time:=true`를 적용합니다.
- **좌표계 통일:** ROS 2, WebSocket, REST API, SQLite의 모든 2D/3D 좌표 `(x, y, z)`는 **`map`(= Sim World) 좌표계, 단위 미터(`float`, m)** 로 통일합니다. 픽셀 좌표 변환은 Frontend 렌더링 레이어에서만 수행합니다.
- **카메라 프레임 및 인코딩:** `/camera/rgb`(`rgb8`), `/camera/depth`(`32FC1`, m), `/camera/semantic`(`32SC1`), `/camera/camera_info`는 모두 `640×480 @ 10~15Hz`, `BEST_EFFORT`, `frame_id: "camera_optical_frame"`을 따릅니다.
- **DB 및 이미지 저장:** SQLite(`web/backend/data/fire_digger.db`)에는 메타데이터와 URL 경로만 저장하고, 실제 스냅샷 이미지는 로컬 폴더(`web/backend/static/snapshots/`)에 저장합니다. (DB에 이미지 바이너리 직접 저장 금지)
- **2차 공식 험지 RL 보행 모델:** 2차 통합 시뮬레이션(PC A, `Smooth_Trees` 포함 경사 험지)의 공식 보행 정책은 **`isaac_sim/rl/checkpoints/curriculum_phase5_best.pt`** (`LOCOMOTION = "rl"`, 200 Hz 물리 / 50 Hz 정책, 필요 시 `FIRE_DIGGER_RL_CKPT`로 지정)를 사용합니다. (평지 기본 `SpotFlatTerrainPolicy` 사용 금지)
- **파일 최상단 요약 주석:** 새로 작성하거나 주요 수정하는 모든 소스·설정 파일(`.py`, `.ts`, `.tsx`, `.yaml`, `.sql`, `.sh` 등 — JSON·자동 생성 파일 제외)의 최상단에 3~5줄 이내의 간결한 요약 주석을 작성합니다. (① 파일 역할 1~2줄, ② 연동되는 주요 ROS 토픽·API·모듈, ③ 핵심 역할 변경 시 주석 함께 갱신 / 표기: Python `"""..."""`, TS/React `/** ... */`, YAML/Shell/SQL `#`)

---

## 4. 단계별 개발 및 독립 실행 원칙

- **1차 MVP 우선:** 1차 MVP 코드는 2차 전용 의존성(`ember_interfaces` 커스텀 Action/Service, YOLO 가중치 등)이 없는 환경에서도 정상 빌드·실행되어야 합니다.
- **병렬 검증:** 실제 3-PC 연동 전 `rosbag2`(PC B 검증) 및 `web/backend/mock_bridge.py`(웹 검증)로 각자 독립 테스트가 가능하도록 작성합니다.

---

## 5. 디렉터리 소유권 및 Git 위생

다른 담당자의 영역은 사용자가 명시적으로 요청하지 않는 한 무단 수정하지 않습니다.

| 담당자 | 작업 디렉터리 |
| :--- | :--- |
| **공통** | `docs/`, `AGENTS.md`, `README.md` |
| **유성민 (A · 시뮬레이션)** | `isaac_sim/` |
| **송세진 (B · 비전)** | `ros2_ws/src/ember_vision/` |
| **이소은 (C · Nav2/미션)** | `ros2_ws/src/ember_navigation/`, `ros2_ws/src/ember_mission/` |
| **나연수 (D · 웹/브리지)** | `ros2_ws/src/ember_bridge/`, `web/backend/`, `web/frontend/` |
| **2차 공통 인터페이스** | `ros2_ws/src/ember_interfaces/` |

- **대용량 바이너리 커밋 금지:** `.usd` 대용량 에셋, `rosbag2`, 학습 데이터셋, `.pt`/`.onnx` 모델 가중치, `fire_digger.db`, 테스트 스냅샷 이미지는 Git에 커밋하지 않습니다.
- **용도별·개인 에이전트 설정 커밋 금지:** 루트 `AGENTS.md`에는 팀 전체가 공유하는 범용 지침만 유지합니다. 개인 작업용·용도별 에이전트 프로파일 및 로컬 스킬(`.agents/`, `.agent/`, `AGENTS.local.md`, `CLAUDE.local.md`, `GEMINI.local.md`)은 `.gitignore`로 제외하며, 팀 합의 없이 Git에 강제 추가(`git add -f`)하거나 커밋하지 않습니다.
