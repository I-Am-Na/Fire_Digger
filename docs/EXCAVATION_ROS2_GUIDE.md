# EXCAVATION_ROS2_GUIDE: 후진 견인 굴착 인터페이스 수정 및 ROS 2 구현 지침 (AI Agent용)

- **문서 목적:** AI Agent가 `ExcavateEmber.action` 인터페이스 확장과 **갈퀴 접지·고정 + 본체 저속 후진(`/cmd_vel`) 견인 굴착** ROS 2 파이프라인을 일관되게 구현할 수 있도록 계약, 아키텍처, 예외 처리, 검증 절차를 정의합니다.
- **기준 문서:** `docs/INTERFACE_SPEC.md` (SSOT), `docs/PRD.md`, `AGENTS.md`
- **전역 환경:** ROS 2 Jazzy · `rmw_fastrtps_cpp` · `ROS_DOMAIN_ID=116` · PC B 전 노드 `use_sim_time:=true` · 좌표계 `map` (m, rad)

---

## 1. 배경 및 설계 원칙

1. **물리적 전제 (본체 후진 견인 굴착, Drag-Rake):**
   - Spot Arm 단독 수평 긁기 토크는 약 40~50 N 수준으로 토양·부엽토 굴착에 부족합니다.
   - 따라서 **팔을 내려 갈퀴를 지면에 접지·고정(버팀 자세)**한 뒤, **로봇 본체가 저속 후진(`/cmd_vel`, `linear.x < 0`)**하며 갈퀴를 끌어 굴착합니다.
2. **보행 정책 독립성 (평지 선행 구현 → 험지 RL 무수정 교체):**
   - 굴착 Action 서버는 보행 RL 내부 API를 직접 호출하지 않고 표준 **`/cmd_vel`** 로 후진 명령을 발행합니다.
   - 이를 통해 1차 평지 정책(`SpotFlatTerrainPolicy`)에서 굴착 파이프라인을 먼저 완성·검증한 뒤, 추후 험지 RL 정책으로 교체해도 굴착 ROS 2 코드를 유지할 수 있습니다.
3. **험지 대응형 팔 제어 (평지 고정 각도 하드코딩 금지):**
   - 15~20° 경사지에서는 몸체 `roll/pitch`와 전방 지면 높이가 크게 달라지므로 고정 관절 각도로 내리면 안 됩니다.
   - **지면 접촉 감지 기준 상대 압입**(접촉 시점 높이를 `0`으로 잡고 `dig_depth_m`만큼 추가 압입) 또는 **`base_link` 기준 `target_point.z` + 로봇 `roll/pitch` 보정** 방식으로 구현합니다.
4. **험지 RL 모델(`prepare_spot.py`)과의 물리 규격 일치:**
   - `isaac_sim/rl/prepare_spot.py`에 정의된 `STOW` 각도와 갈퀴 치수·질량을 반드시 동일하게 유지합니다.
   - `STOW` (deg): `sh0=0, sh1=-160, el0=167, el1=0, wr0=-7, wr1=0, f1x=0`
   - 갈퀴: `RAKE_KG = 0.6`, `arm0_link_wr1` 부착, 충돌 박스 `offset=(0.18, 0, 0.0175)`, `size=(0.28, 0.24, 0.105)`

---

## 2. 인터페이스 수정 사양 (`ember_interfaces`)

### 2.1 `docs/INTERFACE_SPEC.md` 반영 대상 (하위 호환 확장)
기존 필드는 이름·타입을 그대로 유지하고, 본체 후진 굴착에 필요한 3개 필드(`drag_distance_m`, `error_code`, `dragged_distance_m`)만 추가합니다. 구현 완료 시 `docs/INTERFACE_SPEC.md` 1.3절과 동기화합니다.

### 2.2 `ros2_ws/src/ember_interfaces/action/ExcavateEmber.action`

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
string message                      # 상태 요약 또는 상세 실패 사유 (장애물 중단 시 "OBSTRUCTION: ..." 접두사 유지)
float32 elapsed_sec                 # 소요 시간 (초)
float32 dragged_distance_m          # 실제 후진 견인 거리 (m)
---
# Feedback: 굴착 진행률
string phase                        # "POSITIONING" | "DIGGING" | "RETRACTING"
float32 progress                    # 0.0 ~ 1.0
```

### 2.3 `ros2_ws/src/ember_interfaces/srv/CaptureVerify.srv`
`docs/INTERFACE_SPEC.md` 2.4절 원안을 그대로 포함합니다.

```ros2
# Request
string mission_id
string mode                         # "BEFORE_EXCAVATE" | "AFTER_EXCAVATE"
geometry_msgs/Point suspect_point   # 1차 의심 지점 World 좌표 (m)
---
# Response
bool success                        # 서비스 실행 성공 여부
bool verified                       # AFTER_EXCAVATE 시 노출 잔불 최종 확정 여부 (BEFORE 시 false)
float32 max_temp_c                  # 측정 최고 온도 (°C)
string rgb_path                     # 촬영된 RGB 스냅샷 로컬 경로
string thermal_path                 # 촬영된 열화상 스냅샷 로컬 경로
string message                      # 상세 로그 또는 실패 사유
```

---

## 3. ROS 2 패키지 구현 지침

### 3.1 1단계: `ros2_ws/src/ember_interfaces/` 생성 (PC A · PC B 공통 빌드)
- **빌드 타입:** `ament_cmake` (`rosidl_default_generators`)
- **디렉터리 구조:**
  ```text
  ros2_ws/src/ember_interfaces/
  ├── CMakeLists.txt
  ├── package.xml
  ├── action/
  │   └── ExcavateEmber.action
  └── srv/
      └── CaptureVerify.srv
  ```
- **필수 의존성 (`package.xml` / `CMakeLists.txt`):**
  - `geometry_msgs`, `action_msgs`, `rosidl_default_generators` (`buildtool_depend`), `rosidl_default_runtime` (`exec_depend`), `<member_of_group>rosidl_interface_packages</member_of_group>`
- **빌드 및 확인:**
  ```bash
  cd ~/Fire_Digger/ros2_ws
  source /opt/ros/jazzy/setup.bash
  colcon build --packages-select ember_interfaces
  source install/setup.bash
  ros2 interface show ember_interfaces/action/ExcavateEmber
  ros2 interface show ember_interfaces/srv/CaptureVerify
  ```
- **주의:** 1차 MVP 패키지(`ember_navigation`, `ember_vision`, `ember_bridge`)는 `ember_interfaces` 없이도 단독 빌드되어야 하므로, `ember_interfaces` 의존성은 2차 굴착/미션 노드가 있는 패키지에서만 선언합니다 (`AGENTS.md` 4절).

---

### 3.2 2단계: `/excavate_ember` Action 서버 아키텍처 (GPU PC A · Isaac Sim 측)

Action 서버는 Isaac Sim 실행 프로세스 내 ROS 2 노드(또는 Isaac Sim 브리지 스크립트와 연동되는 ROS 2 노드)로 구동하며, **단일 스레드 Executor 또는 명시적 Lock**으로 물리 스텝과 ROS 콜백 간 경합을 방지합니다.

#### 입출력 인터페이스 및 QoS
| 방향 | 이름 | 타입 | QoS | 용도 |
| :---: | :--- | :--- | :--- | :--- |
| Action Server | `/excavate_ember` | `ember_interfaces/action/ExcavateEmber` | Action Default (`RELIABLE`) | 굴착 명령 수신·피드백·결과 반환 |
| 입력 | `/odom` | `nav_msgs/msg/Odometry` | `BEST_EFFORT` | 후진 이동 거리 적산, 정체 감지, `roll/pitch` 감시 |
| 입력 | `/spot/back/depth` | `sensor_msgs/msg/Image` (`32FC1`, m) | `BEST_EFFORT` | 후방 장애물 여유 거리 확인 (`BACK_BLOCKED` 판정) |
| 입력 | `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` | `RELIABLE` | `map → base_link` 변환 (`target_point` 리치 검증) |
| 출력 | `/cmd_vel` | `geometry_msgs/msg/Twist` | `RELIABLE` (15~20 Hz) | `DIGGING` 중 저속 후진 명령, 종료·중단 시 즉시 `0` 발행 |

> **중요 (`/cmd_vel` 충돌 방지):** `EXCAVATE` 실행 중에는 `depth_avoid_nav_node`(또는 Nav2)가 `/cmd_vel`을 발행하지 않도록 `mission_manager_node`가 주행 액션을 정지/대기 상태로 전환한 뒤 `/excavate_ember`를 호출해야 합니다.

#### 상태 머신 및 단계별 동작 규약

```text
IDLE ──(Goal 수락 + 사전 검증)──▶ POSITIONING ──(갈퀴 접지·압입 완료)──▶ DIGGING ──(목표 거리 도달)──▶ RETRACTING ──(STOW 완료)──▶ IDLE
                                      │                                     │
                                      └─────────(예외/취소/타임아웃)─────────┴──▶ 즉시 /cmd_vel=0 → RETRACTING → 실패 Result 반환
```

1. **사전 검증 (Goal 수락 직후):**
   - `target_point`(`map`)를 `base_link` 좌표로 변환.
   - 전방 거리 `x`가 유효 리치 범위(`0.65 ~ 0.95 m`, 권장 `0.70 ~ 0.85 m`) 밖이거나 측면 오차 `|y| > 0.35 m`이면 즉시 실패 (`error_code: "OUT_OF_REACH"`).
   - `/spot/back/depth` 중앙 ROI 유효 픽셀 최소 거리가 `drag_distance_m + 0.30 m` 미만이면 후진 불가 판정 (`error_code: "BACK_BLOCKED"`).
2. **`POSITIONING` (`progress`: `0.0 → 0.30`):**
   - `/cmd_vel = 0` 정지 유지.
   - 팔을 `STOW` → 전방 대기 자세 → 지면 방향으로 저속 하강.
   - **지면 접촉 기준 압입:** 갈퀴 지면 접촉(관절 추종 오차 또는 접촉 센서 임계치)을 감지한 뒤 `dig_depth_m`(`0.05` 또는 `0.15 m`)만큼 추가 압입해 버팀 자세로 관절 PD 목표 고정.
   - 하강 중 고정 장애물로 목표 깊이 도달 전 과도한 관절 오차가 지속되면 중단 (`error_code: "OBSTRUCTION"`).
3. **`DIGGING` (`progress`: `0.30 → 0.85`):**
   - 팔은 접지·압입 목표 각도를 고정 유지.
   - `/cmd_vel`로 저속 후진 명령 발행 (`linear.x = -drag_speed_mps`, 기본 `-0.15 m/s`, `linear.y = 0.0`, `angular.z = 0.0`).
   - 매 제어 주기(15~20 Hz)마다 아래 5가지를 감시:
     1. **진행률:** 시작 위치 대비 후진 거리 `d` 계산 → `progress = 0.30 + 0.55 * min(1.0, d / drag_distance_m)`. `d >= drag_distance_m`이면 `RETRACTING` 전이.
     2. **후방 장애물:** `/spot/back/depth` 여유 거리가 `back_stop_dist_m`(기본 `0.35 m`) 미만이면 즉시 정지 후 `RETRACTING` → `error_code: "BACK_BLOCKED"`.
     3. **고정 장애물 걸림 (`OBSTRUCTION`):** 팔 관절 추종 오차가 `arm_error_rad_limit` 초과 **또는** 후진 명령 중 실제 후진 속도가 `stall_speed_mps`(예: `0.03 m/s`) 미만으로 `stall_duration_sec`(예: `1.2 s`) 지속 시 즉시 정지 후 `RETRACTING` → `error_code: "OBSTRUCTION"`, `message: "OBSTRUCTION: ..."`.
     4. **전복 위험 (`TIP_RISK`):** `/odom` 기반 `|roll|` 또는 `|pitch|`가 `max_tilt_deg`(예: `28.0°`) 초과 시 즉시 정지 후 `RETRACTING` → `error_code: "TIP_RISK"`.
     5. **타임아웃 / 취소:** `elapsed_sec > timeout_sec` (`"TIMEOUT"`) 또는 Action Cancel 요청 (`"CANCELED"`) 시 즉시 정지 후 `RETRACTING`.
   - **시뮬레이션 토양 제거 / 잔불 노출 연동:** `d >= expose_trigger_dist_m`(예: `0.25 m`) 도달 시 해당 구역 `soil_cover` 프림 제거(또는 물리 낙엽 이동)로 하부 `exposed_ember` 시맨틱 라벨이 카메라에 노출되도록 처리.
4. **`RETRACTING` (`progress`: `0.85 → 1.0`):**
   - `/cmd_vel = 0`을 최소 `0.3 s` 발행해 본체 완전 정지 확인.
   - 갈퀴를 지면 위로 먼저 수직 상승(끌림 방지)한 뒤 `STOW` 각도로 복귀 및 잠금.
   - 성공/실패 여부와 `error_code`, `dragged_distance_m`, `elapsed_sec`를 담아 Result 반환.

#### 노드 파라미터(YAML) 분리 기준
아래 튜닝 값은 Action 메시지가 아니라 설정 YAML로 분리합니다.
```yaml
excavate_ember_server:
  ros__parameters:
    use_sim_time: true
    default_dig_depth_m: 0.15
    default_drag_distance_m: 0.50
    default_timeout_sec: 15.0
    drag_speed_mps: 0.15           # 후진 속도 크기 (발행 시 음수)
    reach_min_m: 0.65
    reach_max_m: 0.95
    lateral_max_m: 0.35
    back_clear_margin_m: 0.30
    back_stop_dist_m: 0.35
    arm_error_rad_limit: 0.25
    stall_speed_mps: 0.03
    stall_duration_sec: 1.2
    max_tilt_deg: 28.0
    expose_trigger_dist_m: 0.25
```

---

### 3.3 3단계: `mission_manager_node` 연동 규약 (GPU PC B · 호출 측)

1. `APPROACH` 완료: 의심 지점 정면 `0.70 ~ 0.85 m` 정지, 주행 액션 비활성화 확인.
2. 굴착 전 촬영: `/vision/capture_verify` (`mode="BEFORE_EXCAVATE"`) 호출.
3. **1차 얕은 쓸기:** `/excavate_ember` 호출 (`dig_depth_m=0.05`, `drag_distance_m=0.50`).
4. `VERIFY`: `/vision/capture_verify` (`mode="AFTER_EXCAVATE"`) 호출.
   - *(참고)* 본체가 `~0.5 m` 후진했으므로 전방 카메라에서 굴착 지점까지 거리는 `~1.2 ~ 1.35 m`가 되어 지면 시야가 확보됩니다. 만약 시야가 벗어나면 소량 전진 후 재촬영합니다.
5. **2차 깊은 긁기 분기:** 1차 `verified == false`이고 1차 `success == true`이면, 필요 시 정면 리치로 재정렬 후 `dig_depth_m=0.15`로 1회 재실행.
6. **`error_code` 분기 처리:**
   - `"OBSTRUCTION"` / `"BACK_BLOCKED"` / `"TIP_RISK"`: 안전 중단 로그 기록 후 해당 의심 지점 굴착 종료(무한 재시도 금지) → 잔여 순찰(`PATROL`) 복귀.
   - `"OUT_OF_REACH"`: 1회에 한해 `APPROACH` 재정렬 후 재시도.

---

## 4. 단계별 검증 체크리스트 (AI Agent 완료 기준)

1. **인터페이스 빌드 검증 (시뮬레이터 불필요):**
   - `colcon build --packages-select ember_interfaces` 성공
   - `ros2 interface show ember_interfaces/action/ExcavateEmber` 출력이 본 문서 2.2절과 일치
2. **순수 로직 단위 테스트 (ROS/Isaac 비의존):**
   - 상태 머신(`POSITIONING → DIGGING → RETRACTING`), 리치 검증(`OUT_OF_REACH`), 후방 깊이 검증(`BACK_BLOCKED`), 정체/관절오차 감지(`OBSTRUCTION`), 기울기 초과(`TIP_RISK`), 취소(`CANCELED`) 단위 테스트 통과
3. **CLI 단독 실행 테스트 (평지 원본 정책 + Isaac Sim):**
   ```bash
   export ROS_DOMAIN_ID=116
   export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
   ros2 action send_goal /excavate_ember ember_interfaces/action/ExcavateEmber \
     "{mission_id: 'test_001', target_point: {x: 0.8, y: 0.0, z: 0.0}, dig_depth_m: 0.05, drag_distance_m: 0.5, timeout_sec: 15.0}" \
     --feedback
   ```
   - `POSITIONING → DIGGING → RETRACTING` 피드백 순서 및 `STOW` 복귀 확인
   - 완료/중단 시 `/cmd_vel`이 반드시 `0`으로 복귀하는지 확인
   - 평지 실험에서 측정한 **갈퀴 견인 반력 및 본체 피치/밀림 수치**를 기록해 험지 RL 학습 설정(`isaac_sim/rl/fire_digger_rl/postfire_env_cfg.py`) 개선 여부 판단에 공유
4. **험지 통합 검증 (험지 RL 정책 완료 후):**
   - 보행 정책만 험지 RL로 교체한 뒤 15~20° 경사면(오르막/내리막 후진)에서 동일 Action 호출 및 파라미터(`drag_speed_mps`, `max_tilt_deg`) 최종 튜닝
