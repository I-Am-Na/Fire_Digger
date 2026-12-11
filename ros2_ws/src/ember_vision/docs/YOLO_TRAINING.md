# YOLO 학습 데이터 모으기와 학습

## 1. 오전: 데이터 모으기 (Isaac 카메라만 연결되면 바로)

TF나 3D 좌표 검증은 필요 없습니다. Isaac 이 `/camera/semantic_segmentation`, `/camera/semantic_labels`, `/camera/depth` 를 내보내기만 하면 됩니다.

```bash
ros2 launch ember_vision record_dataset.launch.py
# 낮 장면(바위 오탐 포함)도 섞기
ros2 launch ember_vision record_dataset.launch.py time_of_day:=day
```

- 저장 위치: `~/wildfire_dataset/` (`images/train|val`, `labels/train|val`, `data.yaml`). 다시 실행해도 번호를 이어 붙이므로 여러 번 나눠 모아도 됩니다.
- 0.5초(시뮬레이션 시간)마다 한 장. 10장 묶음 단위로 train:val = 8:2.
- 라벨은 세그멘테이션에서 자동으로 만듭니다.
  - `0 hotspot`: 라벨이 `hotspot` 으로 시작하는 물체
  - `1 false_positive`: `rock`, `ash` (열화상에서 2 K 이상 뜨거울 때만, 즉 밤의 바위는 라벨 없음)
- 라벨 확인: 브라우저에서 `http://localhost:8080/stream?topic=/dataset/preview` (빨강 hotspot, 초록 false_positive)
- 일시정지/재개: `ros2 service call /dataset_recorder_node/set_recording std_srvs/srv/SetBool "{data: false}"`
- 진행 상황: 10초마다 `[dataset] 총 N장 ...` 로그

### 좋은 데이터를 모으는 법 (수백 장 목표)

같은 화면만 수백 장 찍으면 의미가 없습니다. 모으는 동안 바꿔 주세요.

1. **카메라를 움직이기**: Isaac 에서 카메라(또는 로봇)를 옮기고 돌려서 거리·각도를 다양하게.
2. **열원 바꾸기**: 원판 위치, 크기, 라벨 깊이(`hotspot_1cm` ~ `hotspot_5cm`, `hotspot_exposed`)를 바꿔 가며.
3. **오탐 넣기**: `rock` 을 여러 개 두고 `time_of_day:=day` 로도 한 번 녹화.
4. **열 조건 무작위화**: 카메라를 많이 못 움직이면 `randomize_thermal` 을 켭니다. 주변 온도(5–30 °C), 낮/밤, 잡음, 기본 덮개 두께를 매 장 바꿉니다.
   ```bash
   ros2 param set /dataset_recorder_node randomize_thermal true
   ```
5. 장수 제한이 필요하면 `ros2 param set /dataset_recorder_node max_images 600`.

### Colab 으로 올리기

```bash
cd ~ && zip -qr wildfire_dataset.zip wildfire_dataset
```
`wildfire_dataset.zip` 을 Google Drive 의 `MyDrive/wildfire/` 에 올립니다.

## 2. 오후: Colab 에서 학습

`tools/train_yolo_colab.ipynb` 를 Colab 에서 엽니다 (런타임 → 런타임 유형 변경 → GPU).
위에서부터 셀을 실행하면 Drive 연결 → 압축 풀기 → 라벨 확인 → 학습 → 평가 → `best.pt`, `best.onnx` 를 Drive 의 `MyDrive/wildfire/models/<RUN_NAME>/` 에 저장합니다.

- 기본 모델은 `yolo11s.pt`. 팀 계획대로 `yolo11n.pt` / `yolov8n.pt` 로 바꿔도 됩니다 (설정 셀의 `MODEL`).
- 입력 이미지의 색이 곧 온도라서 색(HSV) 증강은 꺼 두었습니다.
- **계속 학습**: 데이터를 더 모은 뒤 `START_FROM` 에 지난번 `best.pt` 경로를 넣고, `RUN_NAME` 을 바꿔 다시 실행합니다.
- 수백 장, 80 epoch 기준 Colab T4 에서 대략 10–30분 걸릴 것으로 예상합니다 (실측 아님).

## 3. 학습한 모델로 탐지 (선택)

기본은 OpenCV 탐지 그대로입니다. 모델 파일을 받은 뒤:

```bash
pip install ultralytics          # 노트북에 한 번 (ROS 와 같은 시스템 파이썬, Ubuntu 24.04 는 --break-system-packages 필요할 수 있음)
ros2 launch ember_vision vision.launch.py
ros2 param set /hotspot_detector_node yolo_model ~/models/best.pt
ros2 param set /hotspot_detector_node algorithm yolo        # 되돌리기: algorithm threshold
```

웹의 OpenCV/YOLO 토글은 `/hotspot/set_algorithm` 토픽에 `"yolo"` / `"threshold"` 를 보내면 됩니다.
YOLO 가 `false_positive` 로 본 것은 의심 지점으로 올리지 않습니다.
모델 경로가 없거나 파일이 없으면 전환을 거부하고 OpenCV 로 계속 돕니다. 3D 좌표·중복 억제·굴착 전후 판정은 두 알고리즘이 똑같이 씁니다.

관련 파라미터 (`hotspot_detector_node`): `yolo_model`, `yolo_conf`(0.35), `yolo_imgsz`(640), `yolo_device`(''=자동, 'cpu', '0').
비교 지표(FPS)는 `/hotspot/stats` 의 `algorithm` 별로 기록하면 됩니다 (eval_node 로그에도 FPS 가 나옴).
