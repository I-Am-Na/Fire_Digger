# INTERFACE_SPEC: 비전·탐지(B) 초안 v0.1

팀 공통 규격은 루트 `docs/INTERFACE_SPEC.md` 가 우선이고, 이 문서는 비전 내부 토픽(`/hotspot/*`, `/inspection/*`)의 상세 설명입니다. **[합의 필요]** 표시는 다른 담당과 정해야 하는 항목입니다.
모든 토픽 이름은 `config/vision.yaml` 파라미터라서 합의 결과에 맞춰 바꿀 수 있습니다.

## 0. 공통 규칙

| 항목 | 값 | 비고 |
|---|---|---|
| ROS 2 | Jazzy, Ubuntu 24.04 | |
| 시간 | `use_sim_time: true`, Isaac 의 `/clock` 사용 | 3-PC 모두 같은 시간 기준 |
| 지도 프레임 | `map` | **[합의 필요: C]** |
| 카메라 프레임 | `sim_camera` (Camera Helper 의 frameId) | **[합의 필요: A·C]** TF 트리에 포함되어야 함 |
| 좌표 단위 | m, 온도 °C, 온도차 K | |
| JSON 토픽 | `std_msgs/String`, UTF-8 JSON | 커스텀 msg 빌드 없이 웹 브리지가 바로 파싱 |

## 1. A(Isaac Sim) → B

| 토픽 | 타입 | 주기 | 내용 |
|---|---|---|---|
| `/camera/rgb` | sensor_msgs/Image rgb8 | 10–15 Hz | |
| `/camera/depth` | Image 32FC1 | 10–15 Hz | m, 광축 거리, 하늘은 inf |
| `/camera/semantic` | Image 32SC1 | 10–15 Hz | 정수 ID |
| `/camera/semantic_labels` | String JSON | 같은 주기 | `{"0":{"class":"BACKGROUND"},"2":{"class":"hotspot_3cm"}}` |
| `/camera/camera_info` | CameraInfo | 같은 주기 | |
| `/clock` | rosgraph_msgs/Clock | | |

시맨틱 라벨 규칙: `hotspot_<d>cm`(묻힌 열원, 덮개 d cm), `hotspot_exposed`, `rock`, `ground`. **[합의 필요: A]** 2단계 지중 잔불 장면도 같은 규칙 사용.

## 2. B → 모두 (영상)

web_video_server, 포트 8080, MJPEG.

| 영상 | URL |
|---|---|
| 가상 열화상 | `http://<PC_B>:8080/stream?topic=/camera/thermal_fake&type=mjpeg&quality=70` |
| 탐지 표시 | `http://<PC_B>:8080/stream?topic=/hotspot/debug_image&type=mjpeg&quality=70` |
| RGB | `http://<PC_B>:8080/stream?topic=/camera/rgb&type=mjpeg&quality=70` |

최근 판정 비교 이미지는 영상 스트림이 아니라 `/inspection/result` 의 `urls["compare.png"]` (HTTP 8081) 로 가져갑니다.

`width=320&height=240` 을 붙이면 대역폭이 줄어듭니다.

## 3. B → C(FSM), D(웹): 의심 지점

### `/hotspot/suspects` (String JSON, 2 Hz, 누적 목록)

같은 자리(수평 `merge_radius_m`=0.5 m 이내)에서 반복 탐지되면 하나로 합쳐집니다(중복 억제). `min_hits`(3) 프레임 이상 보여야 목록에 나옵니다.

```json
{"frame_id": "map",
 "suspects": [
   {"id": 3, "state": "suspect", "position": [1.98, 0.29, 0.0], "hits": 42,
    "max_dt_k": 10.1, "last_peak_c": 25.0, "first_seen": 12.3, "last_seen": 18.9,
    "source": "thermal", "score": null, "algorithm": "threshold"}
 ]}
```

`source`: `thermal`(열화상에서 뜨거움) / `smoke`(RGB 연기만 보임, 온도 근거 없음). `score`: YOLO 신뢰도 최댓값, OpenCV 만 썼으면 null. `algorithm`: 마지막으로 탐지한 알고리즘.

`state`: `suspect`(방문 대상) → `inspecting`(굴착 중) → `confirmed`(잔불) / `cleared`(해제, 오탐 포함).
판정이 끝난 지점 근처에서 다시 잡히는 탐지는 그 지점에 흡수되어 새 id 가 생기지 않습니다.

같은 내용이 `/hotspot/suspect_poses` (geometry_msgs/PoseArray, frame `map`) 로도 나옵니다. **[합의 필요: C]** FSM 이 PoseArray 와 JSON 중 무엇을 쓸지.

### `/hotspot/detections` (String JSON, 프레임마다)

```json
{"stamp": 18.9, "camera_frame": "sim_camera", "target_frame": "map", "algorithm": "threshold",
 "ambient_c": 15.0, "proc_ms": 13.4,
 "detections": [{"u": 312.4, "v": 201.7, "area_px": 4900, "peak_c": 25.1, "peak_dt_k": 10.1,
                 "mean_dt_k": 6.2, "bbox": [270, 160, 85, 80], "depth_m": 1.64,
                 "p_cam": [0.05, 0.12, 1.64], "p_map": [1.98, 0.29, 0.0],
                 "suspect_id": 3, "state": "suspect", "score": null, "source": "thermal"}]}
```

### `/hotspot/stats` (String JSON, 2 s)

`{"fps": 14.8, "proc_ms_mean": 13.4, "proc_ms_p95": 16.5, "latency_ms_mean": 41.0, "received": 900, "processed": 890, "skipped": 10, "algorithm": "threshold", "suspects": 2}`

## 4. C(FSM) → B: 굴착 전후 측정

FSM 의 VERIFY 단계와 맞물립니다. **[합의 필요: C]**

| 시점 | 방법 |
|---|---|
| 의심 지점 도착, 굴착 직전 | `/inspection/command` String `"before <id>"` |
| 갈퀴질 끝, 재측정 | `/inspection/command` String `"after <id>"` |
| (대안) 서비스 | `/inspection/target_id` Int32 로 id 지정 후 `/inspection_node/capture_before`, `/inspection_node/capture_after` (std_srvs/Trigger) |

카메라가 목표 지점을 보고 있어야 합니다(반경 `roi_radius_m`=0.3 m 를 열화상에 투영해 측정).

- 측정마다 새 폴더(`suspect_<id>_<HHMMSS>`)에 저장하므로 같은 지점을 다시 재도 이전 기록을 덮지 않습니다.
- `after` 에 id 를 빼면 진행 중인 측정이 하나일 때 그것을 씁니다.
- 다음 경우는 **측정을 거부**하고 파일을 쓰지 않으며, `/inspection/result` 에 `{"status": "error", "phase": ..., "message": ...}` 를 냅니다. FSM 은 이걸 보고 다시 시도하면 됩니다.
  - `before` 없이 `after`
  - `after` 가 `before` 와 같은 영상 프레임 (굴착 후 새 영상이 아직 안 옴)
  - 열화상 프레임이 `max_frame_age_s`(2 s)보다 오래됨
  - 목표가 화면 밖이거나 TF 없음 (`allow_frame_max: true` 로 두면 화면 최고 온도로 재고 판정은 `inconclusive`)
  - 의심 지점 목록에 없는 id

## 5. B → C, D: 판정 결과

### `/inspection/result` (String JSON)

굴착 전 (`status`):
```json
{"suspect_id": 3, "status": "inspecting", "position": [1.98, 0.29, 0.0],
 "before": {"time": 20.1, "measurement": {"peak_c": 25.0, "peak_dt_k": 10.0, "method": "projected", "...": "..."}},
 "urls": {"before_rgb.png": "http://<PC_B>:8081/<세션>/suspect_003_143015/before_rgb.png", "...": "..."}}
```

굴착 후 (`verdict`):
```json
{"suspect_id": 3, "verdict": "confirmed", "reason": "굴착 후 최고 온도 +140.3 K 상승",
 "frame_id": "map", "position": [1.98, 0.29, 0.0],
 "before": {"...": "..."}, "after": {"...": "..."}, "temperature_rise_k": 140.3,
 "files": ["after_rgb.png", "after_thermal.png", "before_rgb.png", "before_thermal.png", "compare.png", "report.json"],
 "snapshot_dir": "<세션>/suspect_003_143015",
 "urls": {"compare.png": "http://<PC_B>:8081/<세션>/suspect_003_143015/compare.png", "...": "..."}}
```

- `verdict`: `confirmed`(잔불) | `cleared`(해제) | `inconclusive`(판정 보류: 목표를 화면에서 못 잡아 비교 불가이거나, 연기를 보고 찾았는데 파 보니 열이 없음. 지점은 다시 `suspect` 로 돌아감 → FSM 이 재측정. 깊은 잔불은 계속 보류될 수 있으니 FSM 에서 재시도 횟수를 제한해야 함). 웹의 FALSE_POSITIVE 표시는 "처음에 의심이었다가 cleared" 로 매핑하면 됩니다. **[합의 필요: D]**
- 사진은 B 의 PC 에서 HTTP(포트 8081)로 제공. `snapshot_url_base:=http://<PC_B 주소>:8081` 로 실행해야 URL 이 채워집니다.
- 마커: `/hotspot/markers`, `/inspection/markers` (MarkerArray, 노랑 의심 / 주황 확인 중 / 빨강 잔불 / 초록 해제).

## 6. D(웹) → B: 알고리즘 전환

| 방법 | 값 |
|---|---|
| `/vision/set_algorithm` (String JSON) | `{"algorithm": "opencv"}` (기본) / `{"algorithm": "yolo"}`. 공통 규격, 웹은 이것을 사용 |
| `/hotspot/set_algorithm` (String) | 내부용: `"threshold"` / `"yolo"` (RGB 연기 모델 `best.pt`, 실패하면 기존 알고리즘 유지) |
| 파라미터 | `ros2 param set /hotspot_detector_node algorithm yolo` |

전환 결과는 탐지 노드가 `/hotspot/algorithm_status`(latched, `{"algorithm": "threshold", "ready": true, "message": "..."}`)로 알리고, 어댑터가 공통 규격 이름으로 바꿔 `/vision/algorithm_status` 로 냅니다. 실패하면 `ready: false` 이고 `algorithm` 은 계속 쓰고 있는 알고리즘입니다.

## 7. 시험용 (굴착 팀 연동 전)

`/thermal_sim_node/set_dug` (std_srvs/SetBool): true 면 묻힌 열원을 굴착된(드러난) 상태로 바꿉니다. **[합의 필요: A]** 실제 굴착 결과를 열화상에 반영하는 방식(덮개 프림 제거 / 라벨 변경).
