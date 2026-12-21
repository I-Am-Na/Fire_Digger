# 연기 탐지 YOLO 학습 자료

잔불 연기 탐지 모델 `ros2_ws/src/ember_vision/best.pt`를 학습할 때 쓴 원본 데이터와 결과입니다. 클래스는 `smoke` 하나이고 입력은 `/camera/rgb`입니다.

**현재 사용하는 모델은 YOLO26n**(`yolo26n_run1`)입니다. YOLO26s(`yolo26s_run1`)는 같은 데이터로 먼저 학습한 비교용 모델입니다.

## 두 모델 비교

| | YOLO26n (현재 사용) | YOLO26s (비교용) |
|---|---|---|
| `best.pt` 크기 | 5.4 MB | 20.3 MB |
| mAP50 | 0.994 | 0.998 |
| mAP50-95 | 0.893 | 0.859 |
| 신뢰도 0.35에서 탐지 (연기 이미지 50장) | 49장 | 49장 |
| 신뢰도 0.35에서 오탐 (전체 75장) | 0건 | 0건 |
| 100 epoch 학습 시간 | 약 6분 | 약 13분 |

- mAP는 `best.pt`에 기록된 학습 당시 검증값입니다. 0.35 기준 결과는 학습 후 검증 데이터로 다시 평가한 값입니다. 0.35는 `hotspot_detector_node`의 기본 `yolo_conf`입니다.
- 모델마다 한 번씩만 학습했고 검증 이미지가 75장이므로 작은 차이로 우열을 단정하지 마세요.
- 학습과 검증 이미지는 모두 Isaac Sim에서 촬영했습니다. 실제 연기에 대한 성능은 확인하지 않았습니다.

## 데이터

| 폴더 | 내용 |
|---|---|
| `01_videos/` | Isaac Sim 연기 촬영 영상 11개 |
| `02_frames_raw/` | 영상에서 추출한 640×480 프레임과 초벌 라벨 485쌍 |
| `03_dataset/` | 최종 YOLO 데이터셋 480쌍, `data.yaml`, 통계, 라벨 확인용 이미지(`preview_boxes/`) |

| 분할 | 연기 있음 | 배경만 | 합계 |
|---|---|---|---|
| train | 350 | 55 | 405 |
| val | 50 | 25 | 75 |

같은 영상의 프레임이 train과 val에 섞이지 않도록 클립 단위로 나눴습니다. val은 `clip08_val_mixed`와 `clip10_bg_val`입니다. 촬영과 데이터셋 생성에는 `../../tools/capture_smoke_dataset.py`와 `../../tools/build_smoke_dataset.py`를 썼습니다.

완전히 검은 이미지가 3장 섞여 있습니다. train의 `clip07_backlight_0021`(연기 라벨 있음)과 `clip09_bg_train_0047`, val의 `clip10_bg_val_0003`입니다. 두 모델 모두 이 상태로 학습하고 평가했으므로 원본 그대로 두었습니다. 다시 학습할 때는 빼는 것이 좋습니다.

## 학습 결과 (`results/<모델>/`)

| 파일 | 내용 |
|---|---|
| `results.png`, `results.csv` | epoch별 손실과 성능 |
| `args.yaml` | 학습 설정 전체 (100 epoch, 640, batch 32, AdamW, lr0 0.002) |
| `BoxPR_curve.png`, `BoxF1_curve.png` | 다시 평가해 그린 PR, F1 곡선 |
| `eval_conf035/` | 신뢰도 0.35의 혼동 행렬, 정답과 예측 비교 이미지 |
| `confusion_matrix_low_conf.png` | 학습 직후 저장된 혼동 행렬 |

`confusion_matrix_low_conf.png`에 배경 오탐이 많이 나오는 것(n 245건, s 374건)은 신뢰도가 아주 낮은 예측까지 모두 셌기 때문입니다. 실제 사용 조건의 결과는 `eval_conf035/confusion_matrix.png`를 보세요.

`results.csv`와 `args.yaml`은 `best.pt`에 저장된 학습 기록에서 꺼낸 것입니다. YOLO26n의 가중치는 패키지 폴더의 `best.pt`와 같은 파일이라 여기에 다시 넣지 않았습니다.

## 다시 학습하기

```bash
pip install ultralytics
cd ros2_ws/src/ember_vision/training/smoke_yolo/03_dataset
yolo detect train model=yolo26n.pt data="$PWD/data.yaml" epochs=100 imgsz=640 batch=32 patience=25 \
  optimizer=AdamW lr0=0.002 hsv_h=0 hsv_s=0 hsv_v=0 degrees=5 scale=0.3
```

Ultralytics가 `data.yaml`의 `path: .`에서 이미지를 찾지 못하면 `path`를 이 폴더의 절대 경로로 바꾸세요. 학습 환경이 다르면 결과가 조금 달라질 수 있습니다. Ultralytics와 이 가중치의 라이선스는 AGPL-3.0입니다.
