# PostFire 평활화 맵 확인

기존 학습 기본값은 `postfire_world_refined`다. 새 지도와 검사 파일은 모두 `isaac_sim/postfire_world_refined_smooth/`에 있다. 검사 장면을 학습용 충돌 파일로 사용하지 않는다.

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
