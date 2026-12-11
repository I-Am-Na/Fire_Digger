# ember_navigation — 사방 depth 기반 국소 회피 (1차, Nav2 미사용)

Spot의 사방 depth 카메라만으로 평지의 나무를 피해 목표까지 이동합니다.
`mission_manager`와의 계약은 INTERFACE_SPEC 그대로 `/follow_waypoints`(`nav2_msgs/action/FollowWaypoints`)를 사용합니다.

## 구성

| 파일 | 역할 |
| :--- | :--- |
| `ember_navigation/depth_projection.py` | depth → base_link/odom 3D 점, 바닥·자기 몸체 제거 (ROS 비의존) |
| `ember_navigation/polar_histogram.py` | 360° 72칸 히스토그램, 각도 팽창, 몸체 표면 여유 거리, 1.5 s 장애물 기억 (ROS 비의존) |
| `ember_navigation/avoid_planner.py` | 방향 선택, 감속, 상태 머신, tabu, 정체·진척 감시, 가속 제한 (ROS 비의존) |
| `ember_navigation/depth_avoid_nav_node.py` | ROS 노드 (15 Hz 제어 루프 + `/follow_waypoints` 액션 서버) |
| `ember_navigation/fake_sim_node.py` | 테스트용 가짜 시뮬레이터 (`/clock`, `/odom`, TF, 카메라별 depth) |
| `ember_navigation/send_waypoints.py` | `/follow_waypoints` 테스트 CLI |
| `config/depth_avoid_nav.yaml` | 실전 파라미터 (**카메라 토픽·장착 자세는 Isaac Sim 값으로 교체 필요**) |
| `config/fake_sim.yaml`, `config/scenarios/*.yaml` | 가짜 시뮬레이터 카메라 정의 / 시나리오 (single_tree, forest, dead_end) |

## 토픽

| 방향 | 이름 | 타입 | QoS |
| :--- | :--- | :--- | :--- |
| 입력 | `cameras.<name>.depth_topic` (기본 `/spot/<name>/depth`) | `sensor_msgs/Image` (32FC1, m) | BEST_EFFORT |
| 입력 | `cameras.<name>.info_topic` | `sensor_msgs/CameraInfo` | BEST_EFFORT |
| 입력 | `/odom` | `nav_msgs/Odometry` | BEST_EFFORT |
| 입력 | `/goal_pose` (또는 파라미터 `goal_x`, `goal_y`) | `geometry_msgs/PoseStamped` | RELIABLE |
| 출력 | `/cmd_vel` | `geometry_msgs/Twist` | RELIABLE, 15 Hz |
| 출력 | `/avoid/state` | `std_msgs/String` | RELIABLE + TRANSIENT_LOCAL |
| 출력 | `/avoid/polar`, `/avoid/heading` | `LaserScan`, `PoseStamped` (디버그) | RELIABLE |
| 액션 | `/follow_waypoints` | `nav2_msgs/action/FollowWaypoints` | default |

`/avoid/state` 값: `IDLE`, `GO_TO_GOAL`, `AVOID`, `ESCAPE`, `ARRIVED`, `FAILED`, `SENSOR_TIMEOUT`

## 빌드 · 단위 테스트 (ROS·시뮬레이터 불필요)

```bash
cd ~/Fire_Digger/ros2_ws
colcon build --packages-select ember_navigation && source install/setup.bash
colcon test --packages-select ember_navigation && colcon test-result --verbose
```

## 가짜 시뮬레이터로 주행 확인 (Isaac Sim 불필요)

```bash
export ROS_DOMAIN_ID=120          # 로컬 테스트 전용 (팀 공용 116과 분리)
ros2 launch ember_navigation fake_sim_test.launch.py scenario:=single_tree rviz:=true
#   single_tree, dead_end: 시나리오 파일의 목표로 자동 출발
#   forest: 자동 목표 없음 → 아래처럼 웨이포인트 액션 전송
ros2 run ember_navigation send_waypoints 10,0 17,-1 20,2

# 다른 확인 방법
ros2 topic echo /avoid/state
ros2 topic echo /fake_sim/collision            # 충돌 시에만 발행
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: map}, pose: {position: {x: 18.0, y: 0.0}}}"
ros2 param set /fake_sim_node publish_cameras false   # 센서 끊김 → 즉시 정지 확인
```

RViz 상단의 `2D Goal Pose` 도구로 목표를 찍어도 됩니다.

## Isaac Sim 연동 (PC B, `ROS_DOMAIN_ID=116`)

1. `config/depth_avoid_nav.yaml`의 `camera_names`와 `cameras.*`(depth/info 토픽, `xyz`, `rpy`)를 실제 값으로 바꿉니다.
   `rpy`는 base_link 기준 camera_link(X 전방) 자세이며, 아래로 숙인 카메라는 pitch를 양수로 넣습니다.
   Spot 5대 구성 예시가 주석으로 들어 있습니다.
2. 로봇을 세워 둔 채 실행하고 RViz에서 `/avoid/polar`의 나무 방향·거리가 맞는지 먼저 확인합니다.
3. 처음에는 `v_max`를 0.3으로 낮춰 주행합니다.

```bash
ros2 launch ember_navigation depth_avoid_nav.launch.py
# map→odom TF를 다른 launch에서 이미 발행하면: publish_map_tf:=false
```

## 주의

- 거리 임계값(`stop_dist`, `safe_dist`, `lookahead_dist`, `escape_*`)은 **로봇 중심이 아니라 몸체 표면 기준** 여유 거리입니다.
- float 파라미터는 YAML에 반드시 소수점으로 적습니다 (`1` → `1.0`).
- 노드는 단일 스레드 executor로 실행합니다. rclpy MultiThreadedExecutor에서는 제어 루프가 1~4 Hz로 떨어지는 것을 확인했습니다.
- `/clock`이 멈추면(시뮬레이터 정지) sim time 기반 타이머도 멈추므로 타임아웃 정지가 발행되지 않습니다. 시뮬레이터가 멈추면 로봇도 멈추므로 1차에서는 허용합니다.
