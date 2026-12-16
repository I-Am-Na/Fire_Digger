# V2-low 사방 Depth 지면 필터

A 시뮬레이션에서 검증한 C 담당 검토용 제안이다. 현재 PC B에는 적용하지 않았다.
기준 커밋은 `9deb132`다. PRD FR-NAV-01·02와 인터페이스 계약의 사방 Depth, `/odom`, `/cmd_vel`을 유지한다.

## 판정 방법

`depth_avoid_nav_node._on_depth`에서 자기 몸체를 제거하고 자세를 반영해 odom 좌표로 변환한 직후에 사용한다.
기존 방식은 월드 Z가 0.1~1.5 m인 점을 남긴다. 제안 방식은 각 위치의 추정 지면에서 0.1~1.5 m 위에 있는 점을 남긴다.

- 카메라별 단일 프레임에서 몸통 기준 XY 8 cm 격자의 최저 높이를 구한다.
- 주변 두 칸 내 최저점에 셀 간 거리에 따른 경사 여유를 더한다. 이웃이 없으면 다섯 칸까지 확장한다.
- 현재 셀의 최저점, 이웃 추정치, 발밑 추정 높이에서 거리만큼 올라갈 수 있는 상한 중 가장 낮은 값을 쓴다. 이웃이 전혀 없는 셀의 최저점은 몸통 Z에서 `base_height`를 뺀 높이로 비교한다.
- 20°는 경사에 따른 높이 차이 보정에 쓴 시험값이다. Spot의 등판 허용각이나 통과 단차를 결정하지 않는다.
- 실제 필터는 NumPy만 사용한다. 지도·시맨틱·그루터기 위치를 입력받지 않는다. 속도, 감속, 메모리, 플래너와 굴착 동작은 유지한다.

## 오프라인 재현

저장소 루트에서 실행한다. 시험에는 NumPy, pytest, 평가에는 SciPy, PyYAML과 로컬 V2-low 생성물이 필요하다.

```bash
python3 -B -m pytest -q -p no:cacheprovider isaac_sim/local_ground/test_ground_filter.py
OPENBLAS_NUM_THREADS=1 python3 -B isaac_sim/local_ground/evaluate.py
```

`evaluate.py`는 V2-low 높이맵에 5 cm 광축 간격으로 광선을 전진시키며 첫 교차점을 보간한다. 카메라는 320×240, 4픽셀 간격이다. PC B의 CameraModel, 자기 점 제거, XY 축소, 72칸 히스토그램, AvoidPlanner 첫 판단을 사용한다. 한 프레임씩 독립 평가한다.

| 2026-12-15 재현 항목 | 기존 | 국소 |
|---|---:|---:|
| 지면만 있는 78곳 × 4대에서 장애물로 남은 지면 점 | 341,042 / 611,655 | 907 / 611,655 |
| 4 m 앞 목표로 첫 판단이 GO_TO_GOAL인 출발점 | 30 / 78 | 78 / 78 |
| 그루터기 점만으로 AVOID에 진입 | 21 / 28 | 28 / 28 |
| 사방 지면과 그루터기를 함께 넣어 AVOID에 진입 | 21 / 28 | 28 / 28 |

- 78곳은 몸통 수평, 지면 위 0.5 m, yaw 0이다. 지면 점 비율은 카메라에 보인 표본 기준이다. 전체 높이맵에서 월드 높이 조건을 만족한 48.56%와 분모가 다르다.
- 그루터기 8개는 `world_gt.json`의 위치·반지름·높이를 적용한 원기둥이다. 1.8 m 거리의 네 방향 중 맵 밖 4개를 제외했다. 그루터기 점만 따로 검사해 지면 오탐에 의한 우회와 구분했다.
- CPU 단일 실행에서 필터만 프레임당 중앙값 0.40 ms, 95백분위 0.49 ms였다. PC B 실시간 부하는 확인 안 함.
- 수평면 윗부분만 보이는 넓은 단차는 지면으로 흡수될 수 있다. 고립점, 낮은 이상치, 물체 뒤 가림, 몸통 높이 오차와 이동 시 Depth·odom 시차에 취약하다. 비어 있는 방향의 주행 허용 여부는 기존 플래너가 결정한다.
- 위 결과는 합성 정지 장면의 첫 방향 판단이다. 거친 지형의 낙차, 다른 물체, 동적 보행, 충돌 없는 완주, ROS 전송은 확인 안 함.

## PC B 적용 제안

C 담당이 검토 후 적용한다. 공유 폴더의 `PC_B_local_ground.patch`에는 노드 수정, 필터, 선택 YAML, 단위시험까지 포함돼 있다. 이 폴더의 `node.patch`는 노드 변경만 검토할 때 쓴다. 두 패치를 중복 적용하지 않는다.

PC B에서 통합 패치 경로를 맞추고 저장소 루트에서 아래 순서로 진행한다. 기존 변경이 있거나 dry-run이 실패하면 해당 버전과 대조한다.

```bash
PATCH_FILE="$HOME/Documents/Fire_Digger_공유/PC_B_local_ground.patch"
patch --dry-run --fuzz=0 -p1 < "$PATCH_FILE"
```

검토와 dry-run이 끝난 뒤 사람이 적용·빌드한다.

```bash
patch --forward --fuzz=0 -p1 < "$PATCH_FILE"
cd ros2_ws
source /opt/ros/jazzy/setup.bash
PYTHONPATH="$PWD/src/ember_navigation" python3 -m pytest -q src/ember_navigation/test
colcon build --packages-select ember_navigation --symlink-install
source install/setup.bash
export ROS_DOMAIN_ID=116
ros2 launch ember_navigation depth_avoid_nav.launch.py extra_params_file:="$PWD/src/ember_navigation/config/local_ground.yaml"
```

통합 launch로 이미 회피 노드를 띄운 경우 두 번째 노드를 실행하지 않는다. 기존 노드에 같은 파라미터를 전달한다. 추가 YAML을 빼고 재시작하면 기존 고정 지면 판정으로 돌아간다. `height_reference: odom`을 유지한다.

다른 터미널에서 같은 ROS 환경을 설정한 뒤 확인한다.

```bash
ros2 param get /depth_avoid_nav_node use_local_ground
ros2 param get /depth_avoid_nav_node height_reference
ros2 topic echo /avoid/state
```

동일 출발점과 경로에서 기존 방식과 비교한다. RViz에서 `/avoid/polar`에 경사 바닥이 벽처럼 남는지, 그루터기 방향 거리가 유지되는지 확인한다. 실제 수신 주기와 `SENSOR_TIMEOUT`, 웨이포인트 3개 이상 완주 및 충돌 여부를 별도 기록한다. PC B의 실행 설정과 실제 카메라 자세는 현장에서 재확인한다.
