# PostFire 평활화 맵 확인

기존 학습 기본값은 `postfire_world_refined`다. 새 지도와 검사 파일은 모두 `isaac_sim/postfire_world_refined_smooth/`에 있다. 검사 장면을 학습용 충돌 파일로 사용하지 않는다.

## 탄 나무 장면 (v2-low-trees)

V2-low 낙엽 장면의 그루터기 8개를 같은 XY의 탄 나무로 교체한다. 원본 `v2-low`는 유지한다.
`assets/dead_tree/dead_tree.usd`와 기존 `v2-low` 낙엽 장면이 필요하다. 에셋 출처는 `assets/CREDITS.md`에 있다.

| 저장소 루트에서 실행할 명령 | 용도 |
|---|---|
| `bash isaac_sim/smooth_effects.sh v2-low-trees` | Phase 5 보행, 첫 낙엽 더미 |
| `bash isaac_sim/smooth_effects.sh v2-low-trees litter-spot 2` | 두 번째 낙엽 더미 |
| `bash isaac_sim/smooth_effects.sh v2-low-trees litter-demo buried` | PC A 단독 시연. Play 후 첫 매립 잔불 자동 접근·견인·회수 |
| `bash isaac_sim/smooth_effects.sh v2-low-trees litter-demo buried2` | PC A 단독 시연. 두 번째 매립 잔불 |
| `bash isaac_sim/smooth_effects.sh v2-low-trees litter-arm buried` | PC B의 주행·굴착 명령 대기 |
| `bash isaac_sim/smooth_effects.sh v2-low-trees litter` | 상공 진단 |
| `bash isaac_sim/smooth_effects.sh v2-low-trees build` | 원본 낙엽 장면이 준비된 상태에서 나무 레이어 재생성 |
| `bash isaac_sim/smooth_effects.sh v2-low-trees check` | 앱 없이 나무와 충돌체, 잔불, 스폰 간격 확인 |

단독 시연은 전면 카메라 연결 후 `Play 후 단독 자동 굴착`이 표시되면 Play를 누른다. 기립 후 시뮬레이션 시간 1초를 기다리고 매립 정답 좌표의 약 0.8m 앞까지 직진·정렬한다. 저장소의 `ros2_ws/src/ember_mission/ember_mission/excavation_core.py`를 직접 불러와 50cm 견인과 팔 회수를 한 번 수행한다. 외부 속도·팔 명령은 구독하지 않는다. 후방 Depth 입력과 비전 탐지·VERIFY는 이 모드에서 사용하지 않는다.

터미널의 `[litter-demo]`에서 접근·굴착 단계와 마지막 견인 거리, 팔 상태, 잔불 노출 여부를 확인한다. 접근 제한 시간은 25초다. Pause는 진행 상태를 유지한다. Stop은 제어를 초기화하고 낙엽과 둔덕, 매립 잔불을 복원한다. `[litter] Stop 초기화 완료`를 확인한 뒤 Play로 다시 시작한다.

`postfire_world_refined_smooth_v2_low/effects_litter/Smooth_Trees.usda`는 옆의 `Smooth_Embers.usda`를 참조한다.
PC A에서 맵을 직접 열 때는 같은 폴더의 `Smooth_Lighting.usdc`가 지형·목재·낙엽 색상과 촬영 조명을 적용한다.
맵을 복사할 때 이 파일도 함께 옮긴다. 실행기는 저장된 보정을 재사용하며 조명 비교 모드에서만 해당 레이어를 끈다.
기존 지도에 이 레이어가 없거나 지형 원본이 바뀌었다면 저장소 루트에서 아래 명령으로 색상과 조명만 저장할 수 있다.
Isaac Sim 앱, Spot, ROS 2, 연기 예열은 시작하지 않는다.

```bash
cd isaac_sim
sim="${ISAAC_ROOT:-$HOME/isaacsim}"
usd=("$sim"/extscache/omni.usd.libs-*/)
packages=("$sim"/extscache/omni.kit.pip_archive-*/pip_prebundle)
LD_LIBRARY_PATH="${usd[0]}bin:$sim/kit:$sim/kit/python/lib:${LD_LIBRARY_PATH:-}" \
PYTHONPATH="${packages[0]}:${usd[0]}" "$sim/kit/python/bin/python3" -B - <<'PY'
from runtime.litter_lighting import save_tree_lighting
save_tree_lighting("postfire_world_refined_smooth_v2_low/effects_litter/Smooth_Trees.usda")
PY
```

`trees_gt.json`은 나무 좌표와 줄기 충돌 반경을 담는다. 시맨틱은 `tree`이며, 충돌은 지면 아래 0.2 m부터 위 1.6 m까지 줄기 원기둥에만 적용한다.
높은 가지가 보행용 수직 광선에 잡히지 않도록 했다. 열화상과 YOLO 실행은 같은 버전의 `litter-thermal`, `litter-yolo`를 사용한다.
`v2-low-trees` 실행 시 Spot 전면·상공 뷰어와 ROS 열화상 노드의 `heat_spread.length_m`은 0.8 m다.
기본 `v2-low`는 1.0 m를 유지한다. 두 버전 모두 최대 반경 5 m와 배경 대비 탐지 기준 +3°C를 사용한다.
기존 학습용 합본 충돌 메시와 `world_gt.json`은 그루터기 원본용이다. 이 장면의 나무 위치는 `effects_litter/trees_gt.json`을 사용한다.

## V2 단차 완화판 (v2-low)

`bash isaac_sim/smooth_effects.sh v2-low`로 Phase 5 보행을 실행한다. 주행과 갈퀴 굴착을 함께 시험하려면 `bash isaac_sim/smooth_effects.sh v2-low litter-arm buried`를 사용한다. 굴착 브리지의 기본 보행 모델은 `rl/checkpoints/curriculum_phase5_best.pt`다. 직접 실행과 `litter-arm` 모두 물리 200 Hz, 정책 추론 50 Hz로 동작한다. `FIRE_DIGGER_RL_CKPT`를 지정하면 해당 파일이 우선한다. 별도 ROS 열화상 노드도 `v2-low litter-yolo` 또는 같은 버전의 `effects_litter/embers_gt.json`을 사용한다.

기존 지형 V2를 입력으로 사용하고 결과를 `postfire_world_refined_smooth_v2_low/`에 별도로 저장한다. 바닥 높이 차는 V2의 78%다. 최대 바닥 경사 15° 미만, 통나무 돌출 20 cm 이하, 돌 13 cm 이하, 낙엽 15 cm 이하를 검사한다. 그루터기 8개는 회피 대상으로 유지한다. `v2_check.json`의 `exposure_m`은 충돌체 꼭짓점의 지면 대비 높이 범위다. `upper_step_m`은 충돌 삼각형 내부와 바닥 경사를 고려한 노출 높이 상한이다. 이동 방향별 통과 가능 여부는 실주행에서 확인한다.

원본 V2가 준비된 PC에서 지형을 재생성할 때는 기존 V2 생성 명령에 `FIRE_DIGGER_SMOOTH_VERSION=v2-low`를 지정해 `create_refined_smooth_v2.py`를 실행한다. 기존 출력은 덮어쓰지 않는다. 통합 장면 검사 명령은 `bash isaac_sim/smooth_effects.sh v2-low litter-check`다.

## V2 통합 장면

저장소 루트에서 실행한다. 기존 명령은 원본 Smooth를 사용한다. 버전만 지정하면 Phase 5 보행으로 첫 낙엽 더미 앞에서 시작한다.

| 명령 | 지형과 동작 |
|---|---|
| `bash isaac_sim/smooth_effects.sh v2` | 기존 완화 지형 V2, Phase 5 보행, 팔 고정 |
| `bash isaac_sim/smooth_effects.sh visual-v2` | 원본 Smooth의 충돌·마찰 유지, Phase 5 보행, 팔 고정 |
| `bash isaac_sim/smooth_effects.sh v2 litter-arm buried` | 완화 지형 V2, Phase 5 보행 정책과 갈퀴, 첫 매립 잔불 |
| `bash isaac_sim/smooth_effects.sh visual-v2 litter-arm buried2` | 원본 Smooth 지형, Phase 5 보행 정책과 갈퀴, 두 번째 매립 잔불 |
| `bash isaac_sim/smooth_effects.sh v2 litter` | 완화 지형 V2, 상공 3분할 |
| `bash isaac_sim/smooth_effects.sh v2 litter-yolo` | PC A에서 ROS 탐지를 별도로 실행할 때 지형 V2의 열원 좌표 사용 |

각 장면은 매립 2개와 노출 6개, 연기 8개를 사용한다. 전면 카메라 연결 완료 후 Play한다. 열화상 ROS 노드를 다른 PC에서 실행하면 선택한 버전과 같은 정답 좌표를 사용한다. 공유 탑뷰 전송은 `FIRE_DIGGER_UPLOAD_MAP=1`을 지정할 때만 켜진다.

- 지형 V2는 `postfire_world_refined_smooth_v2/effects_litter/Smooth_Embers.usda`를 열고 이 폴더의 정답과 비전 설정을 쓴다. 원본과 지형 높이 및 일부 장애물 노출 높이가 다르다. 조명과 낙엽 수는 실행 시 적용한다.
- 시각 V2는 `postfire_world_visual_v2/Smooth_Visual_V2.usdc`에 돔 310, 어두운 지면과 목재, 더미당 500장을 저장한다. 원본 Smooth의 `effects_litter`를 상대 경로로 참조한다. 이 버전은 배경과 잎 수가 고정된다.
- 앱 없는 검사 명령은 `bash isaac_sim/smooth_effects.sh v2 litter-check`와 `bash isaac_sim/smooth_effects.sh visual-v2 check`다. 직접 USD를 열면 로봇과 센서는 자동 실행되지 않는다.

## 팀원 PC에서 Smooth 학습 맵 만들기

저장소에 포함된 `postfire_world_refined/` 7개 파일로 재생성한다. ZIP으로 Smooth를 이미 설치했다면 생성 단계를 건너뛴다. 저장소 루트에서 NumPy, SciPy, OpenUSD(pxr)가 설치된 Python을 사용한다. Isaac Sim 5.1과 Isaac Lab 2.3.2가 기본 경로에 설치된 PC에서는 아래와 같이 실행한다.

```bash
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
usd_lib=$(echo "$lab"/_isaac_sim/extscache/omni.usd.libs-*/)
LD_LIBRARY_PATH="$usd_lib/bin:${LD_LIBRARY_PATH:-}" PYTHONPATH="$usd_lib" \
  "$lab/_isaac_sim/python.sh" isaac_sim/create_refined_smooth.py --skip-inspection
```

학습용 파일 7개, 검사 결과 JSON, 바닥 비교 장면 2개가 생성된다. 기존 출력 폴더는 덮어쓰지 않는다. 기본 Spot PPO 단기 시험은 아래 명령으로 별도 실행한다. Vision 150회 비교에는 별도 체크포인트가 필요하다.

```bash
FIRE_DIGGER_WORLD_DIR="$PWD/isaac_sim/postfire_world_refined_smooth" bash isaac_sim/rl/run_spot.sh smoke
```

## Isaac Sim에서 열기

1. 정지 상태에서 File 메뉴의 Open으로 `Floor_Ridge.usdc`를 연다. 뷰포트 카메라 메뉴에서 `Compare_Top` 또는 `Compare_Side`를 고른다. 카메라는 Stage의 `/World/Check/Cameras` 아래에 있다.
2. 왼쪽 주황색은 기존 10 cm, 오른쪽 청록색은 새 2.5 cm 격자다. 원본에서 인접 면이 가장 크게 꺾인 (6.4, 1.3) m 주변 1 m²를 잘라 각각 중심을 맞췄다. `Floor_Compare.usdc`에서는 출발점 (-7.5, 4.5) m을 같은 방식으로 비교한다. 두 비교 장면은 물리 충돌이 없는 검사 전용이다.
3. 전체 검사본을 함께 생성한 경우에만 3~5단계를 사용한다. 전체 맵은 `Spot_STEP2_refined_smooth.usdc`를 연다. 기존 장애물별 카메라와 `Overview`를 유지했다. `Floor_Top`, `Floor_Side`, `Floor_Wide`는 기본 출발점 부근을 보여준다.
4. Stage의 `/World/Check/Wire` 아래에서 눈 아이콘으로 선을 켜고 끈다. `Floor_Spawn`은 출발점 주변 2 × 2 m, `Floor_All`은 전체 20 × 20 m다. 전체를 켤 때는 중복 표시를 피하도록 `Floor_Spawn`을 끈다. 화면이 빽빽하면 지면에 가까이 접근한다. 표시선은 겹침 방지를 위해 1.5 mm 위에 있으며 물리 충돌이 없다.
5. 실제 바닥 메시 경로는 `/World/PostFireWorld/Terrain`이다. 평활화 맵의 바닥 좌표와 삼각형 인덱스는 학습용 `collision_mesh.usd`의 바닥과 일치한다. 전체 검사본의 장애물 시각 에셋은 이 PC의 `isaac_sim/assets/debris`를 참조한다.

## 재생성과 사용

저장소 루트에서 아래 명령으로 별도 경로에 새 검사본을 만들 수 있다. 이 PC의 OpenUSD와 SciPy를 사용한다. 앱을 열지 않으며 기존 출력 폴더가 있으면 중단한다.

```bash
usd_lib=$(echo "$HOME"/isaacsim/extscache/omni.usd.libs-*/)
LD_LIBRARY_PATH="$usd_lib/bin:$LD_LIBRARY_PATH" PYTHONPATH="$usd_lib" \
  "$HOME/IsaacLab/_isaac_sim/python.sh" isaac_sim/create_refined_smooth.py \
  --output /tmp/postfire_smooth_review
```

공유 폴더의 `Spot_STEP2/Spot_STEP2_refined.usdc`가 있으면 전체 검사 장면도 생성한다. 없으면 해당 장면만 생략한다. 검사본 경로는 `--check-stage`로 지정할 수 있다. 생성 파일은 Git에서 제외한다.

`FIRE_DIGGER_WORLD_DIR`를 지원하는 실행기에만 새 폴더의 절대 경로를 지정한다. 경로를 고정한 평가기는 별도 확인이 필요하다. 기존 평가 기준은 원본 맵으로 유지한다.

## 검사 범위

원본 높이 표본에 표준편차 15 cm 가우시안 필터를 적용한 뒤 3차 스플라인으로 보간했다. 돌·통나무·그루터기 충돌 좌표와 낙엽 충돌 파일은 그대로다. 스폰, 잔불, 연기 기준 높이는 새 바닥에 맞췄다.

`smooth_check.json`에 지면 변화와 인접 삼각형 법선 각도를 기록한다. 장애물별 높이 범위는 돌, 통나무, 그루터기 각 8개, 낙엽 2개 순서다. 통행 검사는 2.5 cm 격자에 투영한 단단한 장애물 중 높이 15 cm 초과 영역을 반경 40 cm만큼 확장한다. 낙엽은 통과 가능한 것으로 본다. 정적 검사만으로 실제 보행 성공률과 GPU 성능은 판단할 수 없다.

## 일반 Smooth 잔불과 연기

`Spot_STEP2_refined_smooth.usdc`와 같은 폴더의 `embers_gt.json`이 필요하다. 저장소 루트에서 최초 1회 `bash isaac_sim/smooth_effects.sh build`로 `postfire_world_refined_smooth/effects_capture/`를 만든다. 기존 출력이 있으면 생성을 중단한다. `bash isaac_sim/smooth_effects.sh check`는 생성된 방출구와 Git 촬영 함수가 만든 기준 설정을 비교한다. 두 명령 모두 Isaac Sim 앱을 띄우지 않는다.

| 명령 | 화면 |
|---|---|
| `bash isaac_sim/smooth_effects.sh sky` | 상공 카메라의 RGB·Semantic·가상 열화상 3분할 |
| `bash isaac_sim/smooth_effects.sh rgb` | 원래 지면과 잔불 8개, 촬영용 Flow 연기 |
| `bash isaac_sim/smooth_effects.sh heat` | 같은 RGB 장면과 별도 열화상 지도 창 |

`ros2_ws/src/ember_vision/tools/capture_smoke_dataset.py`의 기본 `pilot_near_orbit` 설정과 `_create_smoke_emitter`를 그대로 사용한다. 방출구 위치는 각 잔불 바닥에 맞추고 8개가 레이어 1의 시뮬레이터와 렌더러를 공유한다. 촬영용 배경·영상 녹화는 실행하지 않는다. 실행기가 촬영 도구의 `_enable_flow`를 호출하고 예열 110프레임 동안과 이후에 같은 바람 공식을 적용한다. USD만 직접 열면 실행기의 바람 갱신이 빠진다. 예열 완료 로그 뒤에 카메라 목록에서 `Ember_00`부터 `Ember_07`까지 선택할 수 있다.

열 번짐은 RGB·시맨틱 지형에 입히지 않는다. 열화상 지도는 `ember_vision`으로 계산한 전체 지면의 정적 미리보기다. 실시간 카메라 출력은 아래 열화상 노드에서 확인한다. 예전 `effects/`는 보존하며 실행기는 `effects_capture/`만 읽는다.

실시간 열화상이 필요하면 RGB 장면을 연 뒤 Stop 상태에서 Script Editor로 `isaac_sim/run_all.py`를 실행하고 Play를 누른다. 별도 터미널에서 `bash isaac_sim/smooth_effects.sh thermal`을 실행하면 기존 소스의 열화상 노드만 시작한다. 다른 PC에서 같은 노드를 이미 실행하는 경우 중복 실행하지 않는다. `/camera/thermal_fake`와 `/thermal/image_raw`를 확인한다. 센서 그래프의 월드 원점과 일치하는 `odom` 기준으로 좌표를 계산한다. 기존 RL 학습·평가 장면과 팀 공용 설정은 유지된다.

### 상공 카메라에서 열원 확인

실행기는 기본 뷰포트가 실제로 세 프레임을 표시할 때까지 기다린 뒤 새 세션에서 원본의 `/World`만 참조한다. 검사 장면에 저장된 `/Render`는 가져오지 않는다. 연기 예열 110프레임 후 상공 카메라를 연결한다. 이 구성은 기존 창에 저장되지 않으며 다음 실행 때 다시 만들어진다.

`bash isaac_sim/smooth_effects.sh sky`를 실행하고 **Smooth | Sky Thermal View** 창을 확인한다. 카메라 데이터가 대기 상태면 Play를 누른다. 이미 일반 Smooth 촬영 장면(`effects_capture/Smooth_Embers.usda`)이 열려 있다면 Script Editor에서 다음 한 줄로 창을 열 수 있다.

```python
import runpy, os; runpy.run_path(os.path.expanduser("~/rokey3_ws/Fire_Digger/isaac_sim/runtime/sky_view.py"))
```

- 상공 카메라 `/World/Check/Cameras/SkyThermal`은 맵 중앙 월드 Z 12.25 m에서 아래를 본다. 세션에만 추가하며 창을 닫으면 제거한다. 별도 640×640 렌더 결과를 사용하며 ROS 카메라 토픽은 변경하지 않는다.
- 왼쪽은 RGB와 열원 후보 상자, 가운데는 시맨틱 ID별 색상(잔불은 하늘색), 오른쪽은 INFERNO 열화상과 후보별 최고 온도다. 깊이는 온도 합성 시 픽셀의 월드 좌표 계산과 탐지 유효성 확인에 사용한다.
- **이전 잔불 / 다음 잔불**로 각 잔불 중심 위 3.5 m로 이동한다. **전체 맵**으로 복귀한다. **탐지 표시**를 끄면 상자와 글씨를 숨긴다.
- **열 번짐 ON**은 기존 가상 열화상 설정과 정답 열원 위치, 시맨틱, 깊이를 사용한다. **OFF**는 시맨틱 라벨 기반 온도만 남기고 거리 기반 확산을 끈다. 두 모드 모두 열화상 생성에 팀의 `ThermalSimulator`를 사용한다. `exposed_ember`는 모델의 라벨별 온도차를 쓰므로 표시값은 물체에 기록된 온도와 다를 수 있다.
- `ThresholdDetector`는 합성 온도 영상과 유효 픽셀 마스크로 후보를 추출한다. 배경 대비 3°C, 최소 30픽셀을 사용하고 끊긴 깊이와 화면 경계 검사를 거친다. 표시 개수는 단일 프레임 후보 수다. 정답 좌표를 탐지기에 직접 전달하지 않는다. 이 뷰어는 실제 센서 성능 평가나 다중 프레임 확정용이 아니다.

### 낙엽 속 잔불 2개와 노출 잔불 6개 동시 시험

`bash isaac_sim/smooth_effects.sh litter`로 별도 시험 장면을 연다. 기존 촬영 장면이 없을 때만 먼저 `bash isaac_sim/smooth_effects.sh build`로 만든다. 낙엽 레이어는 최초 실행 시 자동으로 생성한다. 생성된 장면은 `bash isaac_sim/smooth_effects.sh litter-check`로 앱 없이 검사한다.

- `effects_litter/Smooth_Embers.usda`는 `effects_capture/Smooth_Embers.usda` 위에 적용된다. 낙엽 관련 모든 모드에서 잔불과 연기 방출구 8쌍을 모두 활성화한다. Ember_00과 Ember_01은 매립하고 Ember_02~07은 기존 위치에 노출한다. 두 더미의 Base 표면 중심에서 수직으로 3 cm 아래에 잔불 중심을 두고 더미 경사에 맞춘다. 잎 장식의 높이는 매립 깊이에 포함하지 않는다. 촬영용 Flow 방출구는 각 더미 표면 위로 옮겼다.
- 예열 후 **낙엽 1** 상공에서 시작한다. **낙엽 2**, **전체 맵** 또는 **이전 잔불 / 다음 잔불**로 8곳을 확인한다. RGB에서 연기, 시맨틱에서 갈색 덮개(`soil_cover`), 오른쪽 열화상에서 열 번짐과 탐지 후보를 비교한다. 이 모드의 탐지 상자는 열화상에만 표시한다.
- **열 번짐 ON/OFF**를 번갈아 누른다. 잔불이 가려졌다면 잔불 라벨은 0 px여도 ON에서 두 더미의 열원이 나타날 수 있다. OFF에서는 가려진 잔불의 확산 효과가 사라진다. 상공 뷰어는 `effects_litter/embers_gt.json`의 좌표 8개와 `buried_ember_zone`·`exposed_ember` 규칙으로 열을 합성한다. 전체 상공에서는 열원 후보가 합쳐질 수 있다. 갈퀴는 두 매립 더미에만 반응한다. 실제 열전도나 연기의 적외선 투과를 시뮬레이션하지 않는다. 별도 ROS 노드는 필요 없다. `thermal` 명령은 기존 노출 잔불 8개 전용이다.

### Spot 전면 카메라와 연기 YOLO

`litter-arm`과 `litter-spot`은 예열 후 뷰포트를 `SpotFrontView`로 전환한다. ROS와 열화상은 같은 위치와 방향의 별도 센서 `camera_link/Camera`를 사용한다. 두 카메라 모두 시점을 잠근다. 맵을 자유롭게 둘러볼 때는 뷰포트에서 `Perspective`를 선택하고 전면으로 돌아올 때는 `SpotFrontView`를 고른다.

PC A에서 아래 순서로 각 터미널을 연다. 같은 도메인에서 PC B가 열화상·탐지 노드를 이미 실행한다면 중복 실행하지 않는다. 이 경우 PC B에도 같은 잔불 8개 좌표와 열 확산 설정이 필요하다.

1. `bash isaac_sim/smooth_effects.sh litter-spot 1` 실행 후 전면 카메라 연결 완료 로그를 기다리고 Play를 누른다. 두 번째 낙엽은 새 세션에서 번호를 2로 바꾼다. 기존 Phase 5 어댑터와 `runtime/setup_sensor_graph.py`가 자동 실행된다. 이동은 PC B의 `/cmd_vel`이 담당한다.
2. `bash isaac_sim/smooth_effects.sh litter-yolo`로 매립 열화상과 탐지 노드를 함께 시작한다. 매립 열화상만 필요할 때는 대신 `litter-thermal`을 사용한다. 두 노드는 시뮬레이션 시각과 월드 원점인 odom을 쓴다. 좌표 JSON은 열 합성에만 사용한다.
3. ROS 2 Jazzy 환경에서 `ROS_DOMAIN_ID=116 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ros2 run rqt_image_view rqt_image_view /hotspot/debug_image`로 RGB와 탐지 상자를 본다. 열화상만 보려면 `/camera/thermal_fake`를 선택한다.
4. `ROS_DOMAIN_ID=116 ros2 topic echo /hotspot/algorithm_status --qos-durability transient_local --once`로 실제 알고리즘이 yolo인지 확인한다. 모델 초기화 실패 시 기존 노드는 threshold로 전환한다.

탐지기는 `YOLO_MODEL` 지정 경로, ember_vision의 `model.pt`, `best.pt` 순서로 선택한다. 사용자 지정 경로가 잘못되면 중단한다. 이 PC의 `best.pt`는 smoke 단일 클래스다. RGB 연기와 열화상 온도 봉우리를 별도로 찾으며 열원만 보이는 경우도 후보로 남긴다. 탐지용 Python은 `~/.venvs/fire-digger-yolo/bin/python`이며 `YOLO_PYTHON`으로 변경할 수 있다. ROS Jazzy 시스템 패키지를 읽는 Python 3.12 가상환경에 CPU용 torch·torchvision, ultralytics, numpy<2, opencv-python<4.12가 필요하다. 모델·가상환경은 커밋하지 않는다.

### Phase 5 속도 및 렌더링 비교

`litter-spot` 기본 경량 모드는 물리 200 Hz, 정책 50 Hz를 유지하고 뷰포트를 640×480으로 설정한다. 시뮬레이션 시간 기준 렌더 목표는 33.3 Hz, 회피 카메라 발행 목표는 11.1 Hz다. 전면 카메라는 4프레임마다 발행한다. 기존 렌더 설정과 비교할 때는 `FIRE_DIGGER_FAST=0 bash isaac_sim/smooth_effects.sh litter-spot 1`을 사용한다. 뷰어 FPS는 열 탐지 창의 갱신 속도다.

#### PC B 전면 카메라 수신 주기 조정

실제 렌더가 14 FPS이고 4프레임마다 발행하면 벽시계 기준 약 3.5 Hz다. 아래 명령은 기본값을 명시해 RGB·Depth·시맨틱·라벨·카메라 정보를 4프레임마다 보낸다. 사방 회피 카메라와 뷰어 갱신 간격은 유지한다.

```bash
FIRE_DIGGER_CAMERA_SKIP=3 bash isaac_sim/smooth_effects.sh litter-spot 1
```

예상 발행률은 실제 렌더 FPS를 `FIRE_DIGGER_CAMERA_SKIP + 1`로 나눈 값이다. PC B에서 `ros2 topic hz /camera/rgb`와 `ros2 topic hz /camera/semantic`을 각각 확인한다. 옵션을 생략해도 일반·경량 모드 모두 기본값은 3이다. 3.5 Hz는 현재 렌더 성능에서의 시험 목표이며 명세의 10~15 Hz 달성 여부는 별도로 확인한다.

모든 모드에서 시맨틱 영상과 라벨은 동일한 발행 게이트를 사용한다. 라벨의 `RELIABLE`과 `TRANSIENT_LOCAL`은 유지한다. 라벨 JSON과 보조 이미지도 같은 주기로 발행될 수 있어 DDS 부하를 확인한다. 명세의 라벨 1 Hz 또는 Latch 조건과 실제 발행 주기는 팀 확인이 필요하다.

Play 후 `[Phase5] RTF`는 실제 1초 동안 진행된 시뮬레이션 초를 뜻한다. 평지 직진에서 RTF와 전진 목표·실측을 비교한다. RTF가 낮으면 먼저 렌더링 부하를 점검한다. 목표에 비해 실측이 낮거나 경사에서 미끄러지면 속도를 높이지 않는다.

PC B에서 기본 회피 주행 설정을 쓰는 경우, 별도 시험으로 `phase5_speed.yaml`을 PC B에 두고 기존 주행 노드를 종료한 뒤 같은 파일이 있는 폴더에서 실행한다. 기존에 다른 extra_params_file을 쓰고 있다면 해당 설정도 함께 유지해야 한다.

```bash
ROS_DOMAIN_ID=116 ros2 launch ember_navigation depth_avoid_nav.launch.py use_sim_time:=true extra_params_file:="$PWD/phase5_speed.yaml"
```

이 옵션은 회피 플래너의 `v_max`만 0.5에서 0.6 m/s로 조정한다. 수동 조종에는 적용되지 않는다. 원복은 추가 설정 없이 기존 실행 명령을 사용한다.

### Phase 5 보행 및 주행·굴착 통합 시험의 Spot Thermal View

저장소 루트에서 아래 두 모드 중 하나만 실행한다. 두 모드 모두 탑뷰 저장, 전면 카메라, 사방 회피 센서와 비전 창을 자동으로 준비한다.

- `bash isaac_sim/smooth_effects.sh litter-spot 1`은 `runtime/spot_phase5_drive.py`로 학습 보행을 실행한다. 팔이 접힌 채 고정되어 굴착할 수 없다.
- `bash isaac_sim/smooth_effects.sh litter-arm` 또는 `litter-arm buried`는 첫 매립 잔불 Ember_00을 정면 2.65 m에 두고 시작한다. `litter-arm buried2`는 두 번째 매립 잔불 Ember_01을 정면 2.60 m에 둔다. Play 후 이동이나 굴착 전에 전면 3분할 창에서 낙엽 위의 RGB 노란 원과 열화상 흰 원, `OpenCV 열원` 수와 최고 온도를 확인한다. 연기 박스만으로는 열원 검출을 확인할 수 없다.
- `bash isaac_sim/smooth_effects.sh litter-arm easy`는 노출 잔불 Ember_04를 정면 2.85 m에 두고 시작한다. 시작 지점은 완만하지만 잔불까지 가는 도중 내리막과 오르막이 있다. 정지 상태에서 먼저 탐지를 확인한다.
- `bash isaac_sim/smooth_effects.sh litter-arm 1`은 `spot_arm_excavate_bridge.py`로 주행과 굴착을 실행한다.

2번 더미는 마지막 숫자를 2로 바꾼다. 센서 연결 완료 후 Play를 누르면 Isaac Sim의 **Spot Thermal View** 창이 전면 카메라 영상으로 갱신된다. 창을 닫았다면 Script Editor에서 `isaac_sim/spot_thermal_view.py`만 다시 실행한다.

두 모드는 Spot 배치 전에 `export_topview_map.py`를 한 번 실행한다. `[topview] 저장` 로그가 뜨면 `isaac_sim/maps/topview_map.png`와 `map_meta.json`이 갱신된다. 촬영에 실패해도 Spot 설정은 계속되므로 기존 파일의 갱신 여부는 로그로 확인한다.

기본값은 로컬 저장이다. 관제 서버의 공유 지도도 갱신하려면 `FIRE_DIGGER_UPLOAD_MAP=1 bash isaac_sim/smooth_effects.sh litter-spot 1`을 실행한다. 서버 주소는 `FIRE_DIGGER_WEB_API_URL`로 지정한다. Script Editor에서 내보내기 스크립트를 단독 실행하면 기존처럼 자동 업로드한다.

- 왼쪽 RGB의 하늘색 상자는 YOLO 연기 후보와 신뢰도, 노란 원은 OpenCV 열원 후보의 최고 온도 위치다. 가운데 시맨틱에서는 낙엽 덮개를 갈색으로 표시한다. 오른쪽 열화상은 열 번짐을 유지하고 같은 위치에 흰 원과 최고 온도를 표시한다. 반경 8픽셀은 표시용이며 굴착 범위나 확정 판정을 뜻하지 않는다.
- Spot 전면 뷰어에서 열원 후보가 가림으로 제외되면 낙엽 덮개 내부만 깊이 요철을 완화해 다시 검사한다. 화면 끝, 덮개 경계와 0.55 m 초과 단차는 유지한다. 로그의 `낙엽 재검출`은 재검사를 통과한 수다. ROS 탐지 노드의 판정은 별도다.
- 매립 좌표는 열 확산 합성에만 사용한다. 탐지는 화면의 유효 깊이와 온도 차를 사용한다. 더미가 멀거나 가려지면 후보가 0개일 수 있다.
- 뷰어가 `runtime/spot_smoke.py`를 위 YOLO 가상환경에서 자동 실행한다. 같은 전면 RGB 프레임으로 연기와 열원을 따로 판정한다. 연기 신뢰도 기준은 0.35다. 추론이 늦으면 이전 프레임의 상자를 지우고 대기 상태를 표시한다. 연결에 실패하면 시맨틱과 열화상은 계속 갱신된다.
- Isaac Sim에서만 볼 때는 별도 터미널이 필요 없다. 이 창은 ROS 탐지 결과를 발행하지 않는다. PC B 연동에 `/hotspot/debug_image` 등이 필요하다면 기존 `litter-yolo` 또는 PC B의 비전 노드를 한 곳에서만 실행한다.

### 연기 탐지용 배경 비교

`v2-low`의 낙엽 장면은 기본으로 촬영 코드의 `pilot_near_orbit` 조명을 적용한다. 방향광 1200과 청회색 돔 260을 사용하며, 지면은 촬영용 BurntSoil 색을 기준으로 명암 변화를 ±15%로 제한한다. 낙엽은 확산색만 줄인다. 태양과 색상은 세션에만 적용한다. Spot 시야각, 연기 8개, 열원, 충돌체, YOLO 임계값 0.35는 유지한다.

같은 스폰에서 Play 후 `[thermal_view]` 로그의 연기 개수, 최고 신뢰도, fps를 비교한다. 최고 신뢰도는 검출된 상자에만 해당한다. 검출이 없는 시점도 함께 센다.

```bash
bash isaac_sim/smooth_effects.sh v2-low
FIRE_DIGGER_SMOKE_LIGHTING=0 bash isaac_sim/smooth_effects.sh v2-low
```

원본과 기존 지형 V2의 `litter`, `litter-spot`, `litter-arm`은 기본으로 어두운 청회색 돔 조명(강도 310), 채도를 낮춘 회갈색 지면과 탄화 목재 색상을 사용한다. 세션에만 적용하며 탑뷰와 카메라 RGB에 함께 반영된다. Flow 방출량, 연기 색, YOLO 신뢰도 기준, 온도와 마찰 설정은 유지한다.

같은 위치와 방향에서 연기 크기와 탐지 횟수를 비교한다. 동일한 더미와 모드로 매번 새 세션을 연다. 아래 명령은 공유 지도를 전송하지 않는다.

```bash
bash isaac_sim/smooth_effects.sh litter-arm 1
FIRE_DIGGER_DARK_BACKGROUND=0 bash isaac_sim/smooth_effects.sh litter-arm 1
```

### 갈퀴로만 낙엽 걷기

`v2-low-trees` 통합 맵은 `litter`, `litter-spot`, `litter-arm` 실행 시 더미당 250장씩 총 500장을 남긴다. 기존 500장 설정의 잎 크기를 유지하고 더미 중심부터 가장자리까지 엇갈리게 절반을 남긴다.

PC B에서는 새 `build_map.py`와 `Fire_Digger_v2_low_trees.zip`을 함께 `isaac_sim/`에 넣고 저장소 루트에서 `python3 isaac_sim/build_map.py`를 실행한다. 압축은 자동으로 풀린다. 최초 배포본 그대로인 경우 기존 장면과 설치 기록을 백업한 뒤 갱신한다. 직접 수정한 파일과 충돌하면 설치를 중단한다. 설치 후 `python3 isaac_sim/build_map.py --check`로 확인한다.

새 전달본의 `Smooth_Trees.usda`는 `Leaves_250.usdc`를 참조해 이전 실행기에서도 더미당 250장이 적용된다. ZIP은 팀원의 소스 코드를 변경하지 않는다. 전달본에서 원본 밀도 비교 옵션까지 사용하려면 갱신된 `runtime/open_smooth_effects.py`가 필요하다.

다른 Smooth 맵은 기존처럼 더미당 500장을 유지한다. 탄 나무 맵의 원본 밀도와 비교하려면 `FIRE_DIGGER_FULL_LEAVES=1 bash isaac_sim/smooth_effects.sh v2-low-trees litter-arm buried`를 사용한다.

저장소 루트에서 `bash isaac_sim/smooth_effects.sh litter-arm 1`로 시작한다. 두 번째 더미는 마지막 숫자를 2로 바꾼다. 전면 카메라 연결 후 Play하고 PC B의 기존 굴착 절차로 시험한다. `litter-spot`은 팔이 고정돼 쓸 수 없다.

- 발이나 몸체가 지나가도 잎은 이동하지 않는다. 기존 보행 충돌면의 모양과 마찰은 유지한다.
- `POSITION` 후 `PLANTED` 상태에서 `HOLD`로 견인할 때만 갈퀴 네 끝의 월드 궤적을 사용한다. 공중 이동과 수직 동작은 제외한다. 수평 1 cm 미만은 누적하고 한 번에 25 cm를 넘는 점프는 건너뛴다.
- 갈퀴가 지난 자리의 잎을 끌고 시각용 둔덕을 최대 5.5 cm 낮춘다. 중심 덮개 3 cm 이상이 걷히고 중심 6.5 cm 안에 잎 중심이 없으면 `buried_ember_zone`을 `exposed_ember`로 바꾼다. `[litter] Ember_00 잔불 노출`과 같은 로그가 남는다.
- 굴착 브리지는 Stop에서 연결 당시의 낙엽 배치를 복원한다. Pause와 팔 회수 중에는 걷힌 상태가 유지된다. 개별 잎의 물리 반력과 잎 사이 충돌은 계산하지 않는다.
- 낙엽 장면의 `semantics:labels:temperature`는 `vision_smooth.yaml`의 주변 온도 및 클래스별 온도차로 계산한 기준값(°C)이다. 현재 야간 바위 21, 지면·통나무·그루터기·낙엽 20이다. 실제 합성 영상은 기존 열 확산과 잡음에 따라 달라진다. ROS 열화상은 기존 클래스 기반 합성을 유지한다.
- 낙엽 맵에는 클래스와 기준 온도를 별도 USD 라벨로 저장한다. 낙엽 씬 실행기는 SyntheticData의 인스턴스 매핑 필터를 `class:*`로 설정한다. 이 필터는 해당 Isaac Sim 세션의 다른 카메라에도 적용된다. `/camera/semantic_labels`에서 클래스만 전달해도 열화상 합성이 가능하다. 이전 장면의 `soil_cover temperature:20` 등 혼합 문자열도 `ember_vision`에서 해석한다.
- 노출 전에는 `soil_cover`가 주로 보인다. 매립 열원은 지도 좌표 기반 열 확산 설정과 함께 시험한다. `exposed_ember`는 갈퀴로 덮개가 걷힌 뒤 확인한다.
