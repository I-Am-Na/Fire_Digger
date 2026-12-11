# ember_vision (B: 비전·탐지)

Isaac Sim 5.1 카메라 영상으로 **가상 열화상을 만들고, 주변보다 뜨거운 지점을 찾아 지도 좌표로 등록하고, 굴착 전후를 다시 재서 잔불인지 판정**하는 ROS 2 Jazzy 패키지입니다.

```
Isaac Sim (RGB, depth, semantic seg, camera_info)
   └─ thermal_sim_node      라벨 → 온도(°C) 맵
        └─ hotspot_detector_node   주변 대비 dT → 임계값 + blob(OpenCV) → depth+camera_info 로 3D → TF 로 map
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
| 출력 | `/camera/thermal_fake` | Image bgr8 | 영상용 (INTERFACE_SPEC 2.1) |
| 출력 | `/hotspot/detections` | String(JSON) | 프레임별 탐지 |
| 출력 | `/hotspot/suspects` | String(JSON), 2 Hz | 누적 의심 지점 (id, state, map 좌표, 최대 dT) |
| 출력 | `/hotspot/suspect_poses` | PoseArray | 같은 내용 |
| 출력 | `/hotspot/markers`, `/inspection/markers` | MarkerArray | 노랑 의심 / 주황 확인 중 / 빨강 잔불 / 초록 해제 |
| 출력 | `/hotspot/debug_image`, `/inspection/compare_image` | Image bgr8 | web_video_server 로 보기 |
| 출력 | `/inspection/result` | String(JSON) | `status: inspecting` / `status: error` 또는 `verdict: confirmed / cleared / inconclusive` + 근거 |
| 입력 | `/inspection/command` | String | `"before 3"`, `"after 3"` |
| 입력 | `/inspection/target_id` + 서비스 `/inspection_node/capture_before`, `/capture_after` | Int32 / Trigger | 서비스 방식 |
| 서비스 | `/thermal_sim_node/set_dug` | SetBool | 굴착 흉내 (굴착 팀 연동 전 시험용) |
| 입력 | `/hotspot/set_algorithm` | String | 웹의 OpenCV/YOLO 토글 |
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
- `rise_threshold_k` (5.0): 굴착 후 최고 온도가 이만큼 오르면 잔불 확인.
- `time_of_day`: `day` 면 바위 오탐이 생겨 KPI-2(오탐률) 실험에 씀.
- `algorithm`: 실행 중 `ros2 param set /hotspot_detector_node algorithm <이름>` 으로 바꿈.
- `max_frame_age_s` (2.0), `allow_frame_max` (false): 굴착 전후 측정을 거부하는 조건 (INTERFACE_SPEC §4).

주의할 점
- 실수 파라미터는 `ros2 param set ... delta_threshold_k 4.0` 처럼 소수점을 붙여야 합니다 (`4` 는 정수라 거부됨).
- 문자열 목록 파라미터(`fixed_deltas`, `dug_labels`)를 비울 때는 `[]` 대신 `[""]` 로 씁니다.
- 스냅샷 HTTP 서버(8081)는 `output_dir` 전체를 LAN 에 공개합니다. 시연용 LAN 에서만 켜 두세요 (`snapshot_http:=false` 로 끔).

## 6. 나중 단계용 자리

- **YOLO**: 들어 있음 (`yolo_utils.py`, 사용법은 [YOLO_TRAINING.md](docs/YOLO_TRAINING.md)).
- **2단계(지중·노출) 탐지**: `detection.register_detector('<이름>', 클래스)`. `detect(temps, valid_mask)` 가 `(ambient, dT, [Blob])` 을 돌려주면 3D 변환·등록·판정은 그대로 쓰입니다.
- **CO 교차 확인**: `/hotspot/suspects` 에 CO 값을 붙이는 노드를 따로 두면 됩니다.

## 7. 파일 구성

```
ember_vision/
  thermal_model.py   라벨→온도 모델 (ROS 무관)
  detection.py       임계값+blob 탐지, 탐지기 레지스트리
  geometry.py        역투영, 투영, TF 계산
  tracking.py        의심 지점 병합·상태
  verification.py    굴착 전후 측정·판정
  image_utils.py     Image↔numpy (cv_bridge 불필요)
  fake_scene.py      가짜 장면
  evaluation.py      3D 오차·탐지율·오탐 계산
  perf.py            FPS·처리 시간 통계
  ros_main.py        노드 공통 main (Ctrl-C 처리)
  yolo_utils.py      YOLO 전처리·라벨 생성·데이터셋 저장·YOLO 탐지기
  *_node.py          ROS 2 노드 6개 (dataset_recorder_node 포함)
tools/   isaac_export_ground_truth.py (Isaac 안에서 실행), check_lan.sh, train_yolo_colab.ipynb
docs/    INTERFACE_SPEC_B.md, LAN_DDS_SETUP.md, YOLO_TRAINING.md, sample_compare_rock.png
launch/  vision.launch.py, fake_test.launch.py, record_dataset.launch.py
config/  vision.yaml, fake_ground_truth.yaml
test/    test_core.py, test_review_fixes.py, test_yolo_dataset.py (ROS 없이 실행)
```
