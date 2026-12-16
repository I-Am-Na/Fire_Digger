# INTERFACE_SPEC: 비전·탐지(B) v0.4 (공통 명세 v1.3 기준)

팀 공통 규격은 루트 `docs/INTERFACE_SPEC.md` 가 우선이고, 이 문서는 비전 내부 토픽(`/hotspot/*`, `/inspection/*`)과 공통 토픽을 내는 어댑터(`vision_spec_adapter_node`)의 동작을 설명합니다. **[합의 필요]** 표시는 다른 담당과 정해야 하는 항목입니다.
모든 토픽 이름은 `config/vision.yaml` 파라미터라서 합의 결과에 맞춰 바꿀 수 있습니다.

**다른 담당과의 연동은 공통 토픽으로만 합니다.** 미션(C)은 `/ember/detected` 와 `/vision/capture_verify`, 웹(D)은 `/ember/detected`(브리지가 DB 업로드)와 `/vision/set_algorithm` 을 씁니다. `/hotspot/*`, `/inspection/*` 는 B 노드끼리, 그리고 rviz·디버깅용입니다.

## 0. 공통 규칙

| 항목 | 값 | 비고 |
|---|---|---|
| ROS 2 | Jazzy, Ubuntu 24.04 | |
| 시간 | `use_sim_time: true`, Isaac 의 `/clock` 사용 | 3-PC 모두 같은 시간 기준 |
| 지도 프레임 | `map` | 공통 명세 1.1 |
| 카메라 프레임 | `camera_optical_frame` (Z 전방, X 우측, Y 하방) | 공통 명세 1.1. 이미지 `header.frame_id` 를 그대로 씀 |
| 좌표 단위 | m, 온도 °C, 온도차 K | |
| JSON 토픽 | `std_msgs/String`, UTF-8 JSON | 커스텀 msg 빌드 없이 웹 브리지가 바로 파싱 |

## 1. A(Isaac Sim) → B

| 토픽 | 타입 | 주기 | 내용 |
|---|---|---|---|
| `/camera/rgb` | sensor_msgs/Image rgb8 | 10–15 Hz | |
| `/camera/depth` | Image 32FC1 | 10–15 Hz | m, 광축 거리, 하늘은 inf |
| `/camera/semantic` | Image 32SC1 | 10–15 Hz | 정수 ID |
| `/camera/semantic_labels` | String JSON | 1 Hz 또는 latched (`RELIABLE` + `TRANSIENT_LOCAL`) | `{"0":{"class":"BACKGROUND"},"3":{"class":"exposed_ember temperature:314"}}` |
| `/camera/camera_info` | CameraInfo | 같은 주기 | |
| `/clock` | rosgraph_msgs/Clock | | |

시맨틱 라벨(공통 명세 1.2): `exposed_ember`(노출 잔불, 약 285 °C), `buried_ember_zone`(지중 잔불 주변, 약 80 °C), `soil_cover`, `tree`, `ground`. 예전 시험 장면의 `hotspot_<d>cm`(묻힌 열원, 덮개 d cm), `hotspot_exposed`, `rock`, `ash` 도 계속 받습니다.

- Isaac 은 물체에 `class` 와 `temperature` 라벨을 함께 붙이므로 실제 메시지의 class 값은 `"exposed_ember temperature:314"` 처럼 옵니다. `thermal_sim_node` 는 `k:v` 꼴이 아닌 첫 단어를 클래스로 읽고(`"class:exposed_ember temperature:314"` 형식도 받음), `temperature` 값은 쓰지 않습니다. 온도는 클래스별 규칙(`config/vision.yaml`)으로 정합니다.
- 온도가 달라 같은 클래스에 ID 가 여러 개 생겨도 모두 같은 클래스로 처리합니다.

## 2. B → 모두 (영상)

web_video_server, 포트 8080, MJPEG.

| 영상 | URL |
|---|---|
| 가상 열화상 | `http://<PC_B>:8080/stream?topic=/camera/thermal_fake&type=mjpeg&quality=70` |
| 탐지 표시 | `http://<PC_B>:8080/stream?topic=/hotspot/debug_image&type=mjpeg&quality=70` |
| RGB | `http://<PC_B>:8080/stream?topic=/camera/rgb&type=mjpeg&quality=70` |

최근 판정 비교 이미지는 영상 스트림이 아니라 `/inspection/result` 의 `urls["compare.png"]` (HTTP 8081) 로 가져갑니다.

`width=320&height=240` 을 붙이면 대역폭이 줄어듭니다.

## 3. 의심 지점

### `/ember/detected` (공통 명세 2.3, `vision_spec_adapter_node` 발행)

어댑터가 `/hotspot/suspects` 를 받아 공통 규격으로 바꿔 냅니다.

- `/mission/state` 가 `PATROL` 이고 미션이 있을 때만 보고합니다 (`require_patrol: true`).
- `stage`(`default_stage: auto`): 노출 확정 기준(`expose_confirm_temp_c` 180 °C 또는 `expose_confirm_dt_k` 120 K) 이상이면 `confirmed`, 미만(지중 잔불)이거나 연기만 보였으면 `suspect`.
- 같은 미션 안에서는 같은 id, 또는 `merge_radius_m`(0.5 m) 안의 지점을 같거나 낮은 `stage` 로 다시 보고하지 않습니다. `suspect` 로 보고한 지점이 나중에 `confirmed` 기준을 넘으면 한 번 더 보고합니다.
- 이미 보고한 `confirmed` 의 `confirmed_merge_radius_m`(0.8 m) 안에서 나온 `suspect` 는 보고하지 않습니다. 백엔드가 그런 `suspect` 를 확정 열원에 흡수해 기록·방송하지 않으므로(#33), 보내면 미션만 이미 확정된 자리 옆을 다시 파러 갑니다. 반대로 `suspect` 옆의 `confirmed` 는 보내야 백엔드가 승격합니다.
- 거리는 백엔드 DB 와 같이 수평 거리(x, y)로 잽니다.
- 새 `mission_id` 가 오면 어댑터 캐시와 탐지 노드의 의심 지점 목록을 함께 비웁니다. `/hotspot/suspects` 의 `mission_id` 가 어댑터의 미션과 다르면(탐지 노드가 아직 초기화 전) 그 목록은 보고하지 않습니다. 이전 미션·IDLE 때 지점이 새 미션 이름으로 다시 나가지 않게 하기 위해서입니다.
- 공통 명세 v1.3 부터 브리지가 `suspect` 도 DB 에 영구 저장하고, 0.8 m 안에서 `confirmed` 가 오면 승격합니다. 그래서 잘못 낸 `suspect` 는 DB 기록으로 남습니다. 브리지는 업로드를 받은 순서대로 하나씩 처리합니다(대기 최대 200건).

### `/hotspot/suspects` (String JSON, 2 Hz, 누적 목록, B 내부)

같은 자리(수평 `merge_radius_m`=0.5 m 이내)에서 반복 탐지되면 하나로 합쳐집니다(중복 억제). `min_hits`(3) 프레임 이상 보여야 목록에 나옵니다.

```json
{"frame_id": "map", "mission_id": "m_20261210_214500_a1b2",
 "suspects": [
   {"id": 3, "state": "suspect", "position": [1.98, 0.29, 0.0], "hits": 42,
    "max_dt_k": 10.1, "last_peak_c": 25.0, "first_seen": 12.3, "last_seen": 18.9,
    "source": "thermal", "score": null, "algorithm": "threshold"}
 ]}
```

`mission_id`: 탐지 노드가 지금 따르는 미션 (`/mission/state` 기준, 미션 없으면 null). 새 `mission_id` 가 오면 목록을 비우고 이전 미션·IDLE 때 지점은 버립니다. id 는 이어서 매겨 이전 미션과 겹치지 않습니다. 이 값이 현재 미션과 다른 목록은 아직 초기화 전 것이므로 쓰지 마세요.

`source`: `thermal`(열화상에서 뜨거움) / `smoke`(RGB 연기만 보임, 온도 근거 없음). `score`: YOLO 신뢰도 최댓값, OpenCV 만 썼으면 null. `algorithm`: 마지막으로 탐지한 알고리즘.

`state`: `suspect`(방문 대상) → `inspecting`(굴착 중) → `confirmed`(잔불) / `cleared`(해제, 오탐 포함).
판정이 끝난 지점 근처에서 다시 잡히는 탐지는 그 지점에 흡수되어 새 id 가 생기지 않습니다.

같은 내용이 `/hotspot/suspect_poses` (geometry_msgs/PoseArray, frame `map`) 로도 나옵니다 (rviz·디버깅용).

### `/hotspot/detections` (String JSON, 프레임마다)

```json
{"stamp": 18.9, "camera_frame": "camera_optical_frame", "target_frame": "map", "algorithm": "threshold",
 "ambient_c": 15.0, "proc_ms": 13.4,
 "detections": [{"u": 312.4, "v": 201.7, "area_px": 4900, "peak_c": 25.1, "peak_dt_k": 10.1,
                 "mean_dt_k": 6.2, "bbox": [270, 160, 85, 80], "depth_m": 1.64,
                 "p_cam": [0.05, 0.12, 1.64], "p_map": [1.98, 0.29, 0.0],
                 "suspect_id": 3, "state": "suspect", "score": null, "source": "thermal"}]}
```

### `/hotspot/stats` (String JSON, 2 s)

`{"fps": 14.8, "proc_ms_mean": 13.4, "proc_ms_p95": 16.5, "latency_ms_mean": 41.0, "received": 900, "processed": 890, "skipped": 10, "algorithm": "threshold", "suspects": 2}`

## 4. 굴착 전후 측정

### `/vision/capture_verify` (공통 명세 2.4, 미션이 쓰는 경로)

`vision_spec_adapter_node` 가 서비스를 제공합니다 (`ember_interfaces` 가 없으면 꺼짐).

- 최신 `/thermal/image_raw` 에서 `suspect_point` 를 열화상에 투영해 반경 `roi_radius_m`(0.3 m) 안의 최고 온도를 잽니다. 노출 확정 기준은 `/ember/detected` 의 `confirmed` 와 같습니다.
- 측정할 수 없으면 `success: false` 를 돌려주고 스냅샷을 저장하지 않습니다. `message` 는 굴착 서비스의 `"OBSTRUCTION: <상세>"` 와 같이 **`"<코드>: <상세>"`** 형식이라, 미션은 앞의 코드만 보고 다음 행동을 정하면 됩니다.
- 화면 밖 목표를 가장자리 픽셀로 재면 열이 없다고 잘못 판정하므로 재지 않고 `OUT_OF_FOV` 로 돌려줍니다.

| 코드 | 뜻 | 미션 권장 대응 |
|---|---|---|
| `OUT_OF_FOV` | 목표가 화면 밖. 상세에 투영 위치 `u`, `v` 와 화면 크기 | 관측 포즈를 다시 맞추고 재시도 |
| `BEHIND_CAMERA` | 목표가 카메라 뒤 | 관측 포즈를 다시 맞추고 재시도 |
| `NO_VALID_PIXELS` | 목표 둘레에 유효한 열화상 픽셀이 없음 | 관측 포즈를 다시 맞추고 재시도 |
| `NO_FRAME` | 열화상을 아직 받지 못함 | 잠시 후 재시도 |
| `STALE_FRAME` | 열화상이 `max_frame_age_s`(2 s)보다 오래됨 | 잠시 후 재시도 |
| `SAME_FRAME` | `AFTER_EXCAVATE` 가 `BEFORE_EXCAVATE` 와 같거나 더 오래된 프레임 | 잠시 후 재시도 |
| `NO_CAMERA` | camera_info 또는 카메라 프레임 없음 | 잠시 후 재시도, 계속되면 포기 |
| `NO_TF` | map → 카메라 TF 조회 실패 | 잠시 후 재시도, 계속되면 포기 |
| `SNAPSHOT_FAILED` | 스냅샷 저장 실패 | 포기 |
| `BAD_MODE` | `mode` 가 `BEFORE_EXCAVATE` / `AFTER_EXCAVATE` 가 아님 | 포기 (호출 오류) |
| `NOT_PROJECTED` | 목표 투영 없이 잰 값 (내부 오류) | 포기 |

예: `"OUT_OF_FOV: Suspect point is outside camera FOV (u=812, v=300, image 640x480)"`. 코드 목록은 `vision_spec_adapter_node.VERIFY_ERROR_CODES` 와 같습니다. 성공(`success: true`) 응답의 `message` 에는 코드를 붙이지 않습니다.

### `/inspection/command` (B 내부 측정 도구, `inspection_node`)

굴착 전후 비교 사진(`compare.png`)과 판정을 남기는 B 쪽 도구입니다. 미션 연동은 위 서비스를 씁니다.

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

## 5. `inspection_node` 판정 결과 (B 내부)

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

- `verdict`: `confirmed`(잔불) | `cleared`(해제) | `inconclusive`(판정 보류: 목표를 화면에서 못 잡아 비교 불가이거나, 연기를 보고 찾았는데 파 보니 열이 없음. 지점은 다시 `suspect` 로 돌아감 → FSM 이 재측정. 깊은 잔불은 계속 보류될 수 있으니 재시도 횟수를 제한해야 함). 웹은 이 토픽을 쓰지 않고 `/ember/detected` 의 `stage` 로 표시합니다.
- 사진은 B 의 PC 에서 HTTP(포트 8081)로 제공. `snapshot_url_base:=http://<PC_B 주소>:8081` 로 실행해야 URL 이 채워집니다.
- 마커: `/hotspot/markers`, `/inspection/markers` (MarkerArray, 노랑 의심 / 주황 확인 중 / 빨강 잔불 / 초록 해제).

## 6. D(웹) → B: 알고리즘 전환

| 방법 | 값 |
|---|---|
| `/vision/set_algorithm` (String JSON) | `{"algorithm": "opencv"}` (기본) / `{"algorithm": "yolo"}`. 공통 규격, 웹은 이것을 사용 |
| `/hotspot/set_algorithm` (String) | 내부용: `"threshold"` / `"yolo"` (RGB 연기 모델 `best.pt`, 실패하면 기존 알고리즘 유지) |
| 파라미터 | `ros2 param set /hotspot_detector_node algorithm yolo` |

전환 결과는 탐지 노드가 `/hotspot/algorithm_status`(latched, `{"algorithm": "threshold", "ready": true, "message": "..."}`)로 알리고, 어댑터가 공통 규격 이름으로 바꿔 `/vision/algorithm_status` 로 냅니다. 실패하면 `ready: false` 이고 `algorithm` 은 계속 쓰고 있는 알고리즘입니다.
웹은 전환 요청 후 15 s 안에 이 상태가 오지 않으면 실패로 표시하고, 지금 알고리즘을 다시 눌러 재시도할 수 있습니다(#33). 같은 알고리즘을 다시 요청해도 탐지 노드는 탐지기를 새로 만들고 상태를 다시 보냅니다. YOLO 로딩은 CPU 기준 약 3 s 입니다.

## 7. 시험용 (굴착 팀 연동 전)

`/thermal_sim_node/set_dug` (std_srvs/SetBool): true 면 묻힌 열원을 굴착된(드러난) 상태로 바꿉니다. **[합의 필요: A]** 실제 굴착 결과를 열화상에 반영하는 방식(덮개 프림 제거 / 라벨 변경).

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.1 | 2026-12 | 초안 |
| v0.2 | 2026-12-16 | 공통 명세 v1.3 기준 정리: 카메라 프레임 `camera_optical_frame`, 공통 시맨틱 라벨과 실제 `"class temperature:N"` 형식, `/ember/detected` 보고 규칙(새 미션 시 탐지 목록 초기화, `/hotspot/suspects` 의 `mission_id`, suspect DB 저장), `/vision/capture_verify` 화면 밖 목표 거부. C·D 연동은 공통 토픽으로만 한다는 점 명시 |
| v0.3 | 2026-12-16 | `/vision/capture_verify` 실패 `message` 를 `"<코드>: <상세>"` 형식으로 (코드 표 추가) |
| v0.4 | 2026-12-16 | 웹·브리지 #33 반영: 보고한 `confirmed` 0.8 m 안의 `suspect` 는 보고하지 않음(`confirmed_merge_radius_m`), 중복 거리는 수평 기준, 알고리즘 전환 15 s 제한·재시도 동작 설명. `/hotspot/debug_image` 의 연기 박스는 화면에서만 기둥 전체로 그림 |
