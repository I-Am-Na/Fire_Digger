# ember_vision (B: 비전·탐지)

Isaac Sim 5.1 카메라 영상으로 **가상 열화상을 만들고, 주변보다 뜨거운 지점을 찾아 지도 좌표로 등록하고, 굴착 전후를 다시 재서 잔불인지 판정**하는 ROS 2 Jazzy 패키지입니다.

```
Isaac Sim (RGB, depth, semantic seg, camera_info)
   └─ thermal_sim_node      라벨 → 온도(°C) 맵
        └─ hotspot_detector_node   OpenCV(열화상 dT) 또는 YOLO(RGB 연기 best.pt + 열화상 열원) → depth+camera_info 로 3D → TF 로 map
             ├─ vision_spec_adapter_node   /ember/detected, /vision/algorithm_status (docs/INTERFACE_SPEC.md 규격)
             └─ inspection_node    굴착 전 스냅샷 → 굴착 후 재측정 → 온도 상승? confirmed : cleared → 보고서
web_video_server             영상 스트리밍 MJPEG (대시보드용), 스냅샷 폴더는 HTTP 8081 로 공유
eval_node                    3D 좌표 오차·탐지율·오탐·FPS 를 Isaac 정답 위치와 비교해 기록
fake_camera_node             Isaac 없이 시험할 때 Isaac 토픽을 흉내 냄
```

관련 문서: [INTERFACE_SPEC 초안](docs/INTERFACE_SPEC_B.md) · [3-PC LAN·DDS 점검](docs/LAN_DDS_SETUP.md) · [YOLO 데이터 수집·학습](docs/YOLO_TRAINING.md)

**YOLO 학습 데이터 녹화**: `ros2 launch ember_vision record_dataset.launch.py` (Isaac 카메라만 연결되면 바로, 자세한 건 YOLO_TRAINING.md)

## 1. 설치와 빌드

```bash
sudo apt install ros-jazzy-web-video-server python3-opencv python3-numpy python3-yaml
# 패키지 위치: ~/Fire_Digger/ros2_ws/src/ember_vision
cd ~/Fire_Digger/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select ember_vision
source install/setup.bash
```

**YOLO(연기 탐지)도 쓰려면** — 안 해도 OpenCV 탐지는 그대로 동작합니다.

1. 학습한 가중치를 `ros2_ws/src/ember_vision/best.pt` 에 둡니다. `.pt` 는 Git 에 올라가지 않으니 직접 복사하고, 복사한 뒤 다시 빌드합니다.
2. `pip install --break-system-packages ultralytics "numpy<2"` (`numpy<2` 를 빼면 numpy 2.x 가 설치되어 apt 로 깐 패키지와 충돌할 수 있습니다)
3. 실행 중 전환: `ros2 topic pub --once /vision/set_algorithm std_msgs/msg/String '{data: "{\"algorithm\": \"yolo\"}"}'` → `/vision/algorithm_status` 로 성공·실패 확인

ROS 없이 핵심 로직만 시험: `cd ember_vision && python3 -m pytest test -q`

## 2. Isaac Sim 없이 먼저 돌려보기

```bash
ros2 launch ember_vision fake_test.launch.py                    # 밤: 묻힌 열원 2개만 잡힘
ros2 launch ember_vision fake_test.launch.py time_of_day:=day   # 낮: 햇볕 받은 바위도 잡힘(오탐)
```

가짜 장면에는 `hotspot_3cm (2.0, 0.3)`, `rock (2.6, -0.7)`, `hotspot_1cm (3.5, 0.9)` 이 있습니다. 1–2초 뒤:

```bash
ros2 topic echo /hotspot/suspects          # 의심 지점 id 와 map 좌표 (위 좌표와 몇 cm 안에서 맞아야 정상)
# 브라우저: http://localhost:8080/stream?topic=/hotspot/debug_image
#          http://localhost:8080/stream?topic=/camera/thermal_fake
```

굴착 전후 판정 흐름 시험:

```bash
ros2 topic pub --once /inspection/command std_msgs/msg/String "{data: 'before 1'}"
ros2 service call /thermal_sim_node/set_dug std_srvs/srv/SetBool "{data: true}"   # 갈퀴질 흉내: 묻힌 열원이 드러남
ros2 topic pub --once /inspection/command std_msgs/msg/String "{data: 'after 1'}"
ros2 topic echo /inspection/result
ls ~/wildfire_snapshots/*/suspect_001_*/  # before/after 사진, compare.png, report.json (측정마다 새 폴더)
```

낮 모드에서 바위(id 확인 후)를 같은 순서로 하면 `cleared` 가 나와야 합니다. 되돌리기: `set_dug "{data: false}"`.

순서가 틀리면(before 없이 after, 굴착 전과 같은 영상 프레임, 목표가 화면 밖 등) 측정을 거부하고 `/inspection/result` 에 `status: error` 와 이유를 냅니다.

fake_test 는 eval_node 도 같이 띄웁니다. 몇 초마다 이런 로그가 나오면 정상입니다:
`[eval] 탐지 2/2, 오탐 0, 지점 오차 평균 0.017 m ... FPS 14.9` (밤 모드)

## 3. Isaac Sim 5.1 에 연결하기

### 3.1 장면에 라벨 달기 (Semantics Schema Editor, type = `class`)

| 라벨 | 의미 | 온도 모델 |
|---|---|---|
| `hotspot_<d>cm` (예: `hotspot_3cm`) | 덮개 d cm 아래 묻힌 열원 | 지표 dT = 30.1·exp(−d/2.79) K (1 cm→21 K, 5 cm→5 K) |
| `hotspot` | 묻힌 열원, 두께 = `default_cover_cm`(3 cm) | 위와 같음 |
| `hotspot_exposed` | 드러난 불씨 | +150 K |
| `rock` | 바위 | 낮 +12 K(오탐 유도), 밤 +1 K |
| `ground` 등 그 밖 | 지면 | 0 K (+ 저주파 불균일, 잡음) |

묻힌 열원은 지면 위에 **얇은 원판(반지름 20–30 cm, 두께 1 mm)** 을 두고 라벨을 붙이면 됩니다. 색은 지면과 같게 해도 됩니다. 열화상은 이 라벨로만 온도를 만듭니다.

### 3.2 Action Graph (카메라 한 대)

`On Playback Tick` → `Isaac Run One Simulation Frame` → `Isaac Create Render Product`(카메라 프림 지정) → 아래 노드들의 `execIn`, `renderProductPath` 연결

| 노드 | 설정 | 결과 토픽 |
|---|---|---|
| ROS2 Camera Helper | type=`rgb`, topicName=`camera/rgb` | `/camera/rgb` |
| ROS2 Camera Helper | type=`depth`, topicName=`camera/depth` | `/camera/depth` (32FC1, m) |
| ROS2 Camera Helper | type=`semantic_segmentation`, topicName=`camera/semantic`, **enableSemanticLabels=True**, semanticLabelsTopicName=`camera/semantic_labels` | 정수 ID 이미지 + 라벨 JSON |
| ROS2 Camera Info Helper | topicName=`camera/camera_info` | `/camera/camera_info` |
| ROS2 Publish Clock | | `/clock` (`use_sim_time:=true` 에 필요) |

- 네 Helper 의 **frameId 를 같은 값**으로 두세요 (예: `sim_camera`).
- 인스턴스 세그멘테이션도 쓰면 라벨 토픽 기본 이름(`semantic_labels`)이 겹치니 서로 다른 이름을 주세요.
- 세그멘테이션이 컬러(rgba)로 오면 thermal_sim_node 가 에러를 냅니다. 정수 ID(32SC1) 이미지여야 합니다.

실행:

```bash
ros2 launch ember_vision vision.launch.py              # Isaac 재생 중에
ros2 launch ember_vision vision.launch.py time_of_day:=day web_video:=false
```

### 3.3 3D 좌표가 맞는지 확인 (중요)

`hotspot_detector_node` 는 카메라 프레임 → `map` TF 가 있어야 의심 지점을 등록합니다. 없으면 경고 한 번 띄우고 `/hotspot/detections` 에 카메라 좌표(`p_cam`)만 냅니다.

1. 라벨 원판을 **알고 있는 위치**(예: map (2, 0))에 두고 `/hotspot/suspects` 의 position 과 비교합니다.
2. 수십 cm 이상 틀리거나 축이 뒤집혀 있으면 카메라 프레임 규약 문제입니다. `camera_frame_convention` 을 바꿔 봅니다.
   - `optical`(기본): frameId 가 x 오른쪽, y 아래, z 앞
   - `usd`: frameId 가 Isaac 카메라 프림 그대로(-Z 앞, +Y 위)
   - `ros_body`: frameId 가 +X 앞, +Z 위
   ```bash
   ros2 param set /hotspot_detector_node camera_frame_convention usd
   ros2 param set /inspection_node camera_frame_convention usd
   ```
3. Spot 없이 카메라만 있는 테스트 장면이면 정적 TF 하나로 충분합니다:
   `ros2 run tf2_ros static_transform_publisher --x 0 --y 0 --z 0.8 --frame-id map --child-frame-id sim_camera` (+ 카메라 자세)

### 3.4 3D 좌표 오차·FPS 측정 (토요일)

1. Isaac Script Editor 에서 `tools/isaac_export_ground_truth.py` 실행 → `~/wildfire_ground_truth.yaml`
2. map 원점이 Isaac world 원점과 다르면 Nav2 담당에게 map 원점의 world 위치 `[x, y, z, yaw_deg]` 를 받아 `map_origin_in_world` 로 넘깁니다.
3. 실행:
   ```bash
   ros2 launch ember_vision vision.launch.py eval:=true ground_truth_file:=$HOME/wildfire_ground_truth.yaml
   ```
4. 결과: `~/wildfire_snapshots/eval/eval_<시각>.json` (탐지율, 오탐 수, 지점 오차, 프레임 오차 평균±표준편차, FPS) 과 `_frames.csv` (프레임별 오차, 발표 그래프용).

FPS 와 처리 시간은 `/hotspot/stats` 와 탐지 노드 로그 `[stats]` 에도 2초마다 나옵니다. 노트북이 버거우면 `max_rate_hz:=5` 처럼 처리 주기를 제한합니다 (`ros2 param set /hotspot_detector_node max_rate_hz 5.0`).

### 3.5 다른 PC(PC B)로 옮길 때

```bash
ros2 launch ember_vision vision.launch.py snapshot_http:=true snapshot_url_base:=http://<이 PC 의 LAN IP>:8081
```
웹 담당은 `/inspection/result` 의 `urls` 로 전/후 사진을 가져가고, 영상은 `http://<IP>:8080/stream?topic=...` 로 봅니다. LAN 설정은 [LAN_DDS_SETUP.md](docs/LAN_DDS_SETUP.md).

## 4. 토픽·서비스 정리

| 방향 | 이름 | 타입 | 비고 |
|---|---|---|---|
| 입력 | `/camera/rgb`, `/camera/depth`, `/camera/semantic`, `/camera/semantic_labels`, `/camera/camera_info` | Image / String / CameraInfo | 내 Action Graph |
| 출력 | `/thermal/image_raw` | Image 32FC1 (°C) | 가상 열화상 |
| 출력 | `/camera/thermal_fake` | Image bgr8 | 영상용 (INTERFACE_SPEC 2.1). 오른쪽 위 온도 띠, 열원마다 최고 온도 표시 |
| 출력 | `/hotspot/detections` | String(JSON) | 프레임별 탐지 |
| 출력 | `/hotspot/suspects` | String(JSON), 2 Hz | 누적 의심 지점 (id, state, map 좌표, 최대 dT) |
| 출력 | `/hotspot/suspect_poses` | PoseArray | 같은 내용 |
| 출력 | `/hotspot/markers`, `/inspection/markers` | MarkerArray | 노랑 의심 / 주황 확인 중 / 빨강 잔불 / 초록 해제 |
| 출력 | `/hotspot/debug_image`, `/inspection/compare_image` | Image bgr8 | web_video_server 로 보기. 오른쪽 위 온도 띠 포함. YOLO 모드의 debug_image 는 RGB 사진에 열을 색으로 칠하고 연기 박스(하늘색)와 열원 박스를 함께 표시. 연기 모델은 기둥 아래쪽(학습 라벨 약 0.5 m)만 잡으므로 화면의 연기 박스만 위로 이어진 연기 기둥 꼭대기까지 늘려 그린다 (`image_utils.smoke_plume_box`, `/hotspot/detections` 의 bbox·위치 계산은 모델 박스 그대로) |
| 출력 | `/inspection/result` | String(JSON) | `status: inspecting` / `status: error` 또는 `verdict: confirmed / cleared / inconclusive` + 근거 |
| 입력 | `/inspection/command` | String | `"before 3"`, `"after 3"` |
| 입력 | `/inspection/target_id` + 서비스 `/inspection_node/capture_before`, `/capture_after` | Int32 / Trigger | 서비스 방식 |
| 서비스 | `/thermal_sim_node/set_dug` | SetBool | 굴착 흉내 (굴착 팀 연동 전 시험용) |
| 출력 | `/ember/detected` | String(JSON) | 신규 열원 보고. 연기만 보이면 `stage: suspect`, 열이 확인되면 `confirmed` |
| 입력 | `/vision/set_algorithm` | String(JSON) | 웹의 OpenCV/YOLO 토글 (`{"algorithm": "opencv"\|"yolo"}`) |
| 출력 | `/vision/algorithm_status` | String(JSON), latched | 탐지기가 실제로 전환된 뒤 발행. 실패하면 `ready: false` 와 이유 |
| 내부 | `/hotspot/set_algorithm`, `/hotspot/algorithm_status` | String | 어댑터 ↔ 탐지 노드 (`threshold` / `yolo`) |
| 출력 | `/hotspot/stats` | String(JSON) | FPS, 처리 ms, 지연, 건너뛴 프레임 |
| 출력 | `/eval/summary` | String(JSON) | 평가 요약 (eval:=true 일 때) |
| HTTP | `:8081/<세션>/suspect_<id>/*.png` | | 스냅샷 파일 |

모든 토픽 이름은 `config/vision.yaml` 파라미터로 바꿀 수 있습니다.

### 다른 팀원과 맞춰야 할 것 [가정]

- **[가정] 지도 프레임 이름 `map`**: 내비게이션 담당. 다르면 `target_frame` 변경.
- **[가정] 카메라 프레임 TF**: Spot/로봇 담당의 TF 트리에 `sim_camera`(frameId) 가 들어 있어야 함.
- **[가정] 미션 관리 → 나**: 의심 지점에 도착하면 `/inspection/command "before <id>"`, 갈퀴질 끝나면 `"after <id>"` 를 보내 준다.
- **[가정] 나 → 미션 관리/대시보드**: `/hotspot/suspects` 로 방문할 지점을, `/inspection/result` 로 판정을 받는다. 영상은 `http://<PC>:8080/stream?topic=...`.
- **[가정] 굴착 결과가 열화상에 반영되는 방법**: 지금은 `set_dug` 서비스로 흉내. 실제 굴착 팀이 덮개 프림을 치우거나 라벨을 `hotspot_exposed` 로 바꾸는 방식이 정해지면 그에 맞춤.

## 5. 주요 파라미터 (config/vision.yaml)

- `delta_threshold_k` (3.0): 주변 중앙값보다 이만큼 뜨거우면 후보. 5 cm 깊이 열원(약 5 K)까지 잡으려면 3–4 K.
- `min_hits` (3), `merge_radius_m` (0.5): 여러 프레임에서 같은 자리면 하나의 의심 지점으로.
- `reject_cut_off` (true): 화면 끝이나 능선·물체 윤곽에 걸려 잘린 열은 의심 지점으로 등록하지 않음. 열원은 안 보이고 번진 열만 보일 때 엉뚱한 자리를 잔불로 확인하는 것을 막습니다. `/hotspot/detections` 에는 `suspect_id: null` 로 남고, 열원이 온전히 보이면 그때 등록합니다. 연기와 열이 함께 잡힌 탐지는 거르지 않습니다.
- 연기만 보이고 열은 안 보일 때, 연기 밑동이 능선·물체에 가렸거나 연기가 화면 옆에서 잘렸으면 위치를 정하지 않습니다(`p_map: null`, 등록 안 함). 능선 앞 땅을 열원 자리로 잘못 잡는 것을 막습니다. 이 동작은 항상 켜져 있습니다.
- 연기만 보고 잡은 위치는 멀수록 크게 틀려서, 가장 가까이서 잰 위치를 씁니다. 더 멀리서 본 값은 위치에 반영하지 않습니다. 이미 찾은 지점과 합치는 반경도 연기만 본 관측에서는 거리 × 0.3(최대 1 m)까지 넓혀, 같은 열원이 두 지점으로 등록되는 것을 막습니다.
- `rise_threshold_k` (5.0): 굴착 후 최고 온도가 이만큼 오르면 잔불 확인. 연기를 보고 찾은 곳은 열이 없어도 `cleared` 대신 `inconclusive`(판정 보류)로 남깁니다. 불씨가 굴착 깊이보다 깊거나 판 자리가 빗나갔을 수 있기 때문입니다.
- `time_of_day`: `day` 면 바위 오탐이 생겨 KPI-2(오탐률) 실험에 씀.
- `algorithm`: `threshold`(기본) / `yolo`. 실행 중 `ros2 param set /hotspot_detector_node algorithm <이름>` 으로 바꿈.
- `yolo_model` (빈 값 = 패키지의 `best.pt`), `yolo_conf` (0.35), `yolo_device` (`"0"` = GPU).
- `color_mode` (`spec`): `/camera/thermal_fake` 색을 INTERFACE_SPEC 2.2 강도표에 맞춤. `linear` 는 `color_min_c`~`color_max_c` 선형.
- `label_min_dt_k` (3.0): 열화상 영상에서 주변보다 이만큼 뜨거운 곳에 온도를 글자로 표시.
- `max_frame_age_s` (2.0), `allow_frame_max` (false): 굴착 전후 측정을 거부하는 조건 (INTERFACE_SPEC §4).
- `confirmed_merge_radius_m` (0.8, `vision_spec_adapter_node`): 이미 보고한 `confirmed` 의 이 수평 거리 안에서 나온 `suspect` 는 `/ember/detected` 로 보내지 않음. 백엔드가 같은 반경에서 그런 `suspect` 를 확정 열원에 흡수하기 때문(웹·브리지 #33). 0 이면 끔.

### 열 확산 (`thermal_sim_node` 의 `heat_spread.*`, 기본 꺼짐)

열원에 가까운 지면·에셋일수록 온도를 더 올립니다: `ΔT(r) = peak_dT · exp(-r / length_m) × 흡수 계수`. 여러 열원은 더하고, 묻힌 열원은 덮개 두께만큼 약해집니다.

| 파라미터 | 기본값 | 의미 |
|---|---|---|
| `heat_spread.enabled` | `false` | 켜기/끄기. 꺼져 있으면 출력이 기존과 똑같음 |
| `heat_spread.length_m` | `1.0` | 이 거리마다 온도차가 약 37% 로 줄어듦. 클수록 멀리 퍼짐 |
| `heat_spread.max_radius_m` | `5.0` | 이보다 먼 곳은 영향 없음 |
| `heat_spread.time_constant_s` | `0.0` | `0`: 이미 다 퍼진 상태. `0` 보다 크면 시간에 따라 서서히 퍼짐 (아래) |
| `heat_spread.absorption` | `["grass:1.0", "tree:0.8", "rock:0.5", "sky:0.0"]` | 라벨별 열 흡수 계수. 없는 라벨은 1.0 |

```bash
ros2 launch ember_vision vision.launch.py ground_truth_file:=$HOME/wildfire_ground_truth.yaml   # 또는 isaac_sim/embers_gt.json
ros2 param set /thermal_sim_node heat_spread.enabled true
```

**시간에 따른 열 전달**: `time_constant_s` 를 켜면 열이 가까운 곳부터 퍼져 위 공식의 값까지 오릅니다. 열 손실이 있는 1차원 열전도 식의 해를 씁니다. 빠르게 퍼지게 하려면 값을 줄이세요.

```bash
ros2 param set /thermal_sim_node heat_spread.length_m 0.3
ros2 param set /thermal_sim_node heat_spread.time_constant_s 60.0   # 켠 뒤 1분이면 30 cm 거리에서 최종값의 약 89%, 3분이면 약 100%
```

- 시간은 **확산과 시간 효과가 모두 켜진 첫 프레임부터** 셉니다(영상의 시각 기준). 껐다 켜거나 Isaac 을 stop/play 하면 0 부터 다시 시작합니다.
- 드러난 불씨는 처음부터 뜨겁고, 묻힌 열원은 덮개 두께만큼 늦게 지표로 올라옵니다.
- 실제 흙은 훨씬 느립니다. `time_constant_s = length_m² / 열확산율` 이라, 흙의 열확산율을 약 5×10⁻⁷ m²/s 로 보면 `length_m` 0.3 에서 약 50시간입니다. 60초 같은 값은 시연용으로 시간을 줄인 것입니다.
- 도중에 굴착해 열원이 드러나면(`set_dug`) 주변 온도는 그 시각의 노출 열원 값으로 바로 바뀝니다. 굴착 시점부터 다시 퍼지는 과정은 계산하지 않습니다.

- **열원 위치**: launch 인자 `ground_truth_file` 의 좌표(map). 파일이 없거나 TF 가 없으면 화면에 보이는 hot 라벨 덩어리의 3D 중심을 씁니다. 정답 파일을 쓰면 화면 밖이나 가려진 열원의 열도 반영됩니다.
- **정답 파일이 Isaac world 좌표**이고 map 과 다르면 `map_origin_in_world` 를 eval_node 와 같게 맞춥니다.
- **적용 순서**: 라벨 온도 → 열 확산 → 지면 불균일·센서 잡음 → 색 입히기. 열원 자신의 픽셀에는 같은 열을 두 번 더하지 않습니다.
- **탐지**: 열이 번진 화면에서는 `threshold` 탐지기가 넓게 이어진 덩어리를 **온도 봉우리** 단위로 나눠 열원을 찾습니다. 번지지 않은 화면은 기존 방식으로 찾습니다(열원끼리 아주 가까이 붙은 드문 경우만 나누는 방식이 다름). 연기 YOLO 의 열 확인도 같은 봉우리를 쓰므로, 옆 불씨가 데운 땅을 열원으로 보지 않습니다.
- **`length_m` 은 0.3 이하를 권합니다.** 클수록 약한 지중 열원이 옆 불씨의 열에 묻혀 봉우리 자체가 사라집니다. 무작위 가짜 장면 150개(열원 282개)의 탐지율입니다.

  | `length_m` | 노출 열원 | 지중 열원 (`buried_ember_zone`) | 약한 지중 열원 (`hotspot_3cm`) | 오탐/장 |
  |---|---|---|---|---|
  | 꺼짐 | 90/90 | 100/102 | 90/90 | 0 |
  | 0.1 | 90/90 | 100/102 | 90/90 | 0 |
  | 0.3 | 90/90 | 100/102 | 82/90 | 0.05 |
  | 0.5 | 90/90 | 102/102 | 57/90 | 0.11 |
  | 1.0 | 90/90 | 79/102 | 19/90 | 0.07 |

- 열원 앞을 나무가 가리거나 화면 밖 열원의 열이 들어오면 드물게 오탐이 남습니다.

주의할 점
- 실수 파라미터는 `ros2 param set ... delta_threshold_k 4.0` 처럼 소수점을 붙여야 합니다 (`4` 는 정수라 거부됨).
- 문자열 목록 파라미터(`fixed_deltas`, `dug_labels`)를 비울 때는 `[]` 대신 `[""]` 로 씁니다.
- 스냅샷 HTTP 서버(8081)는 `output_dir` 전체를 LAN 에 공개합니다. 시연용 LAN 에서만 켜 두세요 (`snapshot_http:=false` 로 끔).

## 6. 나중 단계용 자리

- **2단계(지중·노출) 탐지**: `detection.register_detector('<이름>', 클래스)`. `detect(temps, valid_mask)` 가 `(ambient, dT, [Blob])` 을 돌려주면 3D 변환·등록·판정은 그대로 쓰입니다.
- **CO 교차 확인**: `/hotspot/suspects` 에 CO 값을 붙이는 노드를 따로 두면 됩니다.

## 7. 파일 구성

```
ember_vision/
  thermal_model.py   라벨→온도 모델, 열원 거리·시간에 따른 열 확산 (ROS 무관)
  detection.py       임계값+blob 탐지, 번진 열의 봉우리 탐지, 잘린 열 판별, 탐지기 레지스트리
  geometry.py        역투영, 투영, TF 계산
  tracking.py        의심 지점 병합·상태
  verification.py    굴착 전후 측정·판정
  image_utils.py     Image↔numpy (cv_bridge 불필요), 열화상 색·온도 띠·온도 글자
  fake_scene.py      가짜 장면
  evaluation.py      3D 오차·탐지율·오탐 계산
  perf.py            FPS·처리 시간 통계
  ros_main.py        노드 공통 main (Ctrl-C 처리)
  yolo_utils.py      YOLO 탐지기(연기 RGB·열화상), 열화상 데이터셋 생성
  *_node.py          ROS 2 노드 7개 (dataset_recorder_node, vision_spec_adapter_node 포함)
tools/   isaac_export_ground_truth.py (Isaac 안에서 실행), check_lan.sh, train_yolo_colab.ipynb
docs/    INTERFACE_SPEC_B.md, LAN_DDS_SETUP.md, YOLO_TRAINING.md, sample_compare_rock.png
launch/  vision.launch.py, fake_test.launch.py, record_dataset.launch.py
config/  vision.yaml, fake_ground_truth.yaml
test/    test_core.py, test_cut_off_heat.py, test_heat_peaks.py, test_heat_rise.py, test_heat_spread.py, test_review_fixes.py, test_smoke_only.py, test_spec_adapter.py, test_thermal_overlay.py, test_yolo_dataset.py, test_yolo_smoke.py (ROS 없이 실행), test_detector_node.py, test_inspection_node.py (ROS 2 필요, 없으면 건너뜀)
best.pt  연기 YOLO 가중치 (Git 제외, 직접 복사)
```
