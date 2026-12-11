# ember_bridge (D: 웹·브리지)

GPU PC B의 ROS 2 토픽과 개인 PC FastAPI 백엔드(`/ws/ros`, `POST /api/embers`)를 연결하는 브리지 패키지입니다. `docs/INTERFACE_SPEC.md`(2·4절)를 준수합니다.

## 1. 의존성 및 빌드 (GPU PC B)

```bash
pip install websockets httpx
cd ~/workspace/Fire_Digger/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select ember_bridge
source install/setup.bash
```

## 2. 실행 (GPU PC B, `ROS_DOMAIN_ID=116`)

```bash
export ROS_DOMAIN_ID=116
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 launch ember_bridge bridge.launch.py backend_http_url:=http://<개인PC_IP>:8000
```

## 3. `mission_manager` 없이 단독 검증 (PC B)

```bash
# 1) 웹에서 [순찰 시작] 클릭 시 명령 수신 확인
ros2 topic echo /mission/command

# 2) 수동으로 PATROL 상태 발행 → 웹 상단바 FSM 상태 갱신 확인 (TRANSIENT_LOCAL QoS 필수)
ros2 topic pub --once --qos-durability transient_local /mission/state std_msgs/msg/String \
  '{data: "{\"mission_id\":\"<미션ID>\",\"state\":\"PATROL\",\"reason\":null,\"current_waypoint_index\":0,\"total_waypoints\":2}"}'
```

## 4. 단위 테스트 (ROS 2 없이 개인 PC에서도 실행 가능)

```bash
web/backend/.venv/bin/pytest ros2_ws/src/ember_bridge/test -q
```
