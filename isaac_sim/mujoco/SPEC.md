# PostFire Spot MuJoCo 환경 명세

0단계 · Fire_Digger `fix/RL` (`ad81617`) · Isaac Sim 5.1 · Isaac Lab 2.3.2

목표는 원본 Spot 정책의 실패를 경사·명령·접촉별로 재현하고, Isaac에서 시험할 수정안 2~3개를 고르는 것이다. 접촉 모델과 장애물 형상이 달라 보상 가중치와 종료 임계값은 PC A에서 확정한다. 1단계는 원본 정책의 평지 보행까지다. 2단계부터 PostFire 평가와 보상 비교를 진행한다.

## 1. 파일과 모듈 간 계약

경로는 이 문서가 있는 디렉터리를 기준으로 한다. 아래는 구현할 인터페이스다. Linux와 macOS에서 CPU로 실행하며 병렬 평가는 `multiprocessing`의 `spawn`을 쓴다. macOS 대화형 뷰어는 `mjpython`으로 실행한다.

| 담당 | 파일 | 입력과 출력 |
|---|---|---|
| Claude | `fetch_assets.py` | 8절의 원본을 `.assets/spot_policy.pt`, `.assets/spot_env.yaml`, `.assets/boston_dynamics_spot/spot_arm.xml` 및 그 옆의 `assets/`에 준비한다. |
| Astra | `robot.py` | `build_robot(asset_dir: Path, out_dir: Path) -> Path`가 `out_dir/spot_stowed.xml`을 반환한다. 루트 body는 `body`, 자유 관절은 `freejoint`다. |
| Claude | `scene.py` | `build_scene(robot_xml: Path, out_dir: Path, litter: bool = True) -> Path`가 `out_dir/postfire_scene.xml`을 반환하고 `out_dir/flat_scene.xml`도 쓴다. 두 장면에서 같은 로봇 XML을 한 번씩 include한다. |
| Claude | `spawn.py` | `terrain_z(x, y) -> float`, `slope_deg(x, y, radius_m=0.5) -> float`, `sample_spawn(rng, max_slope_deg) -> (x, y, z_ground, yaw)`. 고정 평가는 6절에 따라 별도 배정한다. |
| Astra | `policy_io.py` | 모델별 관절 주소를 해석하고 관측·추론·목표각·지연 PD를 처리한다. 환경마다 이전 행동과 지연 버퍼를 따로 둔다. |
| Astra | [`contacts.py`](contacts.py) | `LinkContacts(model).update(model, data)`가 물리 스텝별 world 법선 합력 `force[13,3]`을 반환한다. `ContactJudge(flat=False).step(peak, xyz, tilt_deg)`가 정책 스텝마다 공통 종료와 유예 진단을 구분한 `Decision`을 반환한다. |
| Astra | [`rewards.py`](rewards.py) | `Rewards(io, flat=False, profile="spot", linear_tracking_std=None, yaw_tracking_std=None, contacts=None, weights=None)`의 `update`를 물리 콜백으로 쓰고 `step(obs)`로 보상 14항의 원값·가중값·스텝 기여와 종료 판정을 받는다. 7.3·7.9·7.10절 참조. |
| Claude | [`evaluate.py`](evaluate.py#L310-L359) | 전체 시나리오 배정은 `cases.csv`, 시행별 물성·초기 관절 상태·지연은 `conditions.json`, 실행 인자·버전·장면 정보·근사 조건은 `meta.json`에 저장한다. 첫 에피소드 결과는 `trials.csv`, 경사 구간별·전체 요약은 `summary.csv`, 구간별 명령 요약은 `command_summary.csv`에 저장한다. `cases.csv`는 `--limit` 적용 전에 쓰며 `--cases-only`에서는 이 파일만 생성한다. |

기본 `asset_dir`은 `.assets/`, `out_dir`은 `.assets/generated/`다. 로봇 XML은 메시 경로를 생성 위치 기준으로 해석할 수 있게 작성한다. 장면이 지면·중력·물리 주기를 소유한다. 평지는 높이 0 m인 무한 평면으로 구성한다. 다운로드 원본·생성물·`results/<run>/`은 Git에서 제외한다.

## 2. 좌표계와 관측 48개

MuJoCo world는 `map`과 같다. 길이는 m, 시간은 s, 관절각과 yaw는 rad다. 로봇은 +X 전방, +Y 좌측, +Z 상방이며 양의 yaw는 위에서 본 반시계 회전이다. 루트 자세는 `(x,y,z,qw,qx,qy,qz)`다. `R`은 몸통 좌표를 world로 회전한다. [프로젝트 좌표 규약](../../docs/INTERFACE_SPEC.md#02-좌표계-및-tf-트리-규약-rep-103--rep-105)

정책은 매 20 ms마다 `float32[N,48]`을 받아 `float32[N,12]`를 반환한다. 한 대도 배치 축을 유지한다. 아래 구간은 0부터 시작하며 끝 인덱스는 제외한다. `q`, `dq`, `q0`, `a_prev`는 모두 3절의 정책 순서다.

| 구간 | 관측 항목 | 계산과 단위 | spot_env.yaml | Isaac Lab 2.3.2 |
|---|---|---|---|---|
| `[0:3]` | base_lin_vel | `Rᵀ v_com_world`, 몸통 질량중심 속도, m/s | 331–358 | `flat_env_cfg.py:81–83`, `observations.py:54–58` |
| `[3:6]` | base_ang_vel | `Rᵀ ω_world`, rad/s | 359–386 | `flat_env_cfg.py:84–86`, `observations.py:64–68` |
| `[6:9]` | projected_gravity | `Rᵀ (0,0,-1)`, 단위 벡터 | 387–414 | `flat_env_cfg.py:87–91`, `observations.py:74–78` |
| `[9:12]` | velocity_commands | 몸통 기준 `(vx,vy,wz)`, m/s, m/s, rad/s | 415–421 | `flat_env_cfg.py:92`, `velocity_command.py:106–108,130–134` |
| `[12:24]` | joint_pos | `q - q0`, rad | 422–449 | `flat_env_cfg.py:93–95`, `observations.py:212–219` |
| `[24:36]` | joint_vel | `dq - dq0`, 기본 속도 0, rad/s | 450–477 | `flat_env_cfg.py:96–98`, `observations.py:257–264` |
| `[36:48]` | actions | 직전 정책 원출력 `a_prev`, 리셋 직후 0 | 478–483 | `flat_env_cfg.py:99`, `observations.py:657–664`, `action_manager.py:364–365,385–391` |

몸통 원점 속도만 얻은 경우 `v_com_world = v_origin_world + ω_world × (p_com_world - p_origin_world)`로 보정한다. 몸통에 합산한 팔·갈퀴 질량도 반영한다. 이미 몸통 기준인 각속도는 그대로 쓴다. 중력의 물리값은 `(0,0,-9.81)` m/s²다. 근거는 `spot_env.yaml:19–24`, `articulation_data.py:60–64,788–790,822–837,1041–1048`이다.

관측을 위 순서로 연결한다. 각 항목의 scale·clip은 null이고 잡음은 꺼진다. TorchScript 내부 normalizer는 Identity다. 지형 높이는 보상 계산에만 쓴다. 근거는 `spot_env.yaml:327–330,357–358,385–386,413–414,420–421,448–449,476–477,482–483`, `flat_env_cfg.py:80–106`, `postfire_env_cfg.py:200,218–220`, 정책 아카이브의 `policy/code/__torch__/omni/isaac/lab_tasks/utils/wrappers/rsl_rl/exporter.py:7–14`다.

## 3. 관절 매핑과 기본 자세

정책 순서 P는 관절 종류마다 왼앞·오른앞·왼뒤·오른뒤 순이다. Menagerie 순서 M은 각 다리마다 `hx,hy,kn`이다. M은 다리 12축만 추린 순번이다. 실제 주소는 이름으로 찾은 관절의 `jnt_qposadr`, `jnt_dofadr`와 같은 이름의 actuator ID를 각각 사용한다.

| P | Isaac / MuJoCo 이름 | M | 양의 축 | q0 (rad) | spot_arm.xml 관절 줄 |
|---:|---|---:|---|---:|---:|
| 0 | fl_hx | 0 | +X | 0.1 | 108 |
| 1 | fr_hx | 3 | +X | -0.1 | 129 |
| 2 | hl_hx | 6 | +X | 0.1 | 150 |
| 3 | hr_hx | 9 | +X | -0.1 | 171 |
| 4 | fl_hy | 1 | +Y | 0.9 | 112 |
| 5 | fr_hy | 4 | +Y | 0.9 | 133 |
| 6 | hl_hy | 7 | +Y | 1.1 | 154 |
| 7 | hr_hy | 10 | +Y | 1.1 | 175 |
| 8 | fl_kn | 2 | +Y | -1.5 | 119 |
| 9 | fr_kn | 5 | +Y | -1.5 | 140 |
| 10 | hl_kn | 8 | +Y | -1.5 | 161 |
| 11 | hr_kn | 11 | +Y | -1.5 | 182 |

- 관측 변환은 `P = M[[0,3,6,9,1,4,7,10,2,5,8,11]]`이다. 제어 변환은 `M = P[[0,4,8,1,5,9,2,6,10,3,7,11]]`이다. 12축 모두 부호 +1, 영점 차이 0 rad이다.
- **기본값과 선택 규칙**은 `spot_env.yaml:128–135,422–442,450–470,489–493`, `spot.py:151–161`, `flat_env_cfg.py:52,93–99`에서 확인했다. 전체 관절 선택식은 `.*`다. `articulation.py:146–148,288–308`이 PhysX의 `dof_names`를 읽고 `actions_cfg.py:39`, `joint_actions.py:64–77`이 그 순서를 유지한다.
- **12축의 명시적 순서**는 NVIDIA PhysX 보조 자료 `spot_physx_IO_descriptors.yaml:24–54,160–172`에서 대조했다. 이 자료는 6.1용이다. 5.1의 YAML과 Lab 소스만으로는 실행 시 열거 순서가 확정되지 않는다. PC A에서 `env.unwrapped.scene["robot"].joint_names` 및 `joint_actions.py:69–73`의 로그를 P와 비교한다. 불일치 시 실제 12개 이름으로 양방향 순열을 다시 만든 뒤 평가한다.
- **축과 부호**는 5.1 `spot.usd`를 OpenUSD 26.11의 `Sdf.Layer.FindOrOpen(...).Export("spot.usda")`로 변환해 확인했다. `spot.usda:1498–1520,1551–1573,1655–1677,1708–1730,1812–1834,1865–1887,1969–1991,2022–2044,2133–2231`에서 각 관절의 `axis`와 양쪽 단위 회전을 위 XML과 대조했다. YAML 111행이 참조하는 4.0 USD도 같은 12축이다. PostFire는 5.1 자산을 사용한다. [prepare_spot.py 37–56행](../rl/prepare_spot.py#L37)

## 4. 정책 출력과 PD 구동

물리 한 스텝은 0.002 s다. 정책 한 번에 물리 10스텝을 실행한다. 20초는 정책 1,000회, 물리 10,000회다. `spot_env.yaml:19,65,689`, `flat_env_cfg.py:318–329`가 기준이다.

1. 현재 관측으로 `a = policy(obs)`를 구한다. `q_target = q0 + 0.2 * a`를 계산하고 다음 관측에 쓸 `a_prev = a.copy()`를 저장한다. 출력에 별도 tanh나 ±1 제한을 적용하지 않는다. `spot_env.yaml:484–493`, `flat_env_cfg.py:52`, `joint_actions.py:169–178,190–199`, `rl_cfg.py:181` 참조.
2. 매 물리 스텝에 같은 목표각을 지연 버퍼에 넣고 현재 `q,dq`로 토크를 다시 계산한다. 리셋마다 환경별로 hip 8축과 knee 4축에 각각 지연 정수 하나를 0~4에서 균등 추출한다. 범위는 0~8 ms다. 리셋 후 첫 목표로 버퍼를 채운다. `actuator_pd.py:326–367`, `circular_buffer.py:135–141` 참조.
3. 목표 속도와 추가 토크는 0이다. `τ_raw = 60 * (q_target_delayed - q) - 1.5 * dq`를 아래 한계로 대칭 포화시킨다. 생성 XML에는 이름이 관절과 같은 단위 기어비 토크 모터를 두고 최종 토크를 N·m로 전달한다. 원본 XML의 위치 서보(`kp=500, kv=40`)는 교체한다. `actuator_pd.py:186–200`, `actuator_base.py:372–381`, `spot_arm.xml:70–76,268–288` 참조.

| 축 | Kp (N·m/rad) | Kd (N·m·s/rad) | 토크 한계 | 근거 |
|---|---:|---:|---|---|
| hx, hy | 60 | 1.5 | ±45 N·m | `spot_env.yaml:140–151`, `spot.py:163–170` |
| kn | 60 | 1.5 | ±T(q), 현재 무릎각에 따라 변함 | `spot_env.yaml:152–164`, `spot.py:20–127,171–179` |

**무릎은 Lab 2.3.2의 구현을 따른다.** 배포 YAML에는 `effort_limit: 115`와 빈 조회표가 있다. Lab의 `RemotizedPDActuator`는 고정 한계를 해제하고 101행 표의 0열 각도와 2열 토크를 선형 보간한다. 범위 밖은 가장 가까운 끝값을 쓴다. 예를 들어 `T(-1.5) ≈ 112.98125 N·m`다. `actuator_pd.py:396–398,415–433,439–451`, `linear_interpolation.py:64–85` 참조.

## 5. 로봇과 접촉 분류

- `body`에 팔과 그리퍼를 고정한다. `(sh0,sh1,el0,el1,wr0,wr1,f1x) = (0,-160,167,0,-7,0,0)°`를 rad로 변환한다. 팔의 충돌은 끄고 손목 `wr1`에 갈퀴 상자 하나를 붙인다. 중심은 `(0.18,0,0.0175)` m, MuJoCo 반크기는 `(0.14,0.12,0.0525)` m다. [prepare_spot.py 13–15행, 58–105행](../rl/prepare_spot.py#L58)
- 고정 부분은 평행축 정리로 몸통에 합산한다. 갈퀴 0.6 kg을 포함한 몸통 기준은 24.775 kg이다. 5.1 USD의 다리 질량을 더한 전체 기준은 약 39.667 kg이다. 원본 Menagerie XML의 관성 태그 질량 합은 갈퀴 장착 전 56.351 kg이다. 변환 시 몸통·다리별 질량과 CoM·관성 차이를 기록하고 중복 합산을 검사한다. `spot.usda:1484,1530,1583,1621`과 대칭인 나머지 세 다리, `spot_arm.xml:101–239`, [RL README 157–159행](../rl/README.md#L157) 참조.
- 충돌 geom은 아래 이름으로 지정한다. `<leg>`는 `fl|fr|hl|hr`다. 여러 조각이면 `_0`부터 번호를 늘린다. 판정은 geom 이름을 논리 링크로 변환한 뒤 수행한다.

| geom | Isaac 대응 링크 | 공통 종료 대상 |
|---|---|---|
| `body_0`, `rake_0` | `body` | 예 |
| `<leg>_uleg_0` | 허벅지 `<leg>_uleg` | 예 |
| `<leg>_lleg_0` | 정강이 `<leg>_lleg` | 예 |
| `<leg>_foot_0` | 발 `<leg>_foot` | 접지·미끄럼만 측정 |

무릎 `<leg>_kn`은 회전 관절이다. 무릎 주변 접촉은 해당 충돌 형상이 속한 허벅지 또는 정강이로 기록한다. Menagerie는 정강이와 발 geom이 같은 body에 있어 body ID만으로 분류하면 발 착지까지 종료된다. `spot_arm.xml:115–122,136–143,157–164,178–185` 참조.

물리 스텝마다 접촉 법선력을 world 벡터로 변환해 대상 링크별로 방향을 맞춰 합산한다. 매 정책 스텝 끝에 최근 물리 표본 3개 중 한 링크라도 합력 크기가 **1 N 초과**면 `body_contact`다. 이는 PhysX 센서의 근사다. 별도 진단에서만 첫 다리 접촉 후 최대 1초를 더 관찰한다. 마지막 0.3초 동안 접촉이 없고 기울기가 계속 30° 이하면 자세 회복으로 기록한다. 몸통 접촉·추락·이탈은 즉시 끝낸다. `flat_env_cfg.py:284–288,327–329`, `velocity_env_cfg.py:74`, `terminations.py:154–162`, [spot_terrain_evaluation.py 103–164행](../rl/spot_terrain_evaluation.py#L103) 참조.

**지면 강성 결정 (2026-12-13).** Claude의 평가 기록에서 기존 지면 기본값 `solref="0.02 1"`은 발이 42~46 mm 침투해 정강이가 지면에 닿았다. 이 접촉도 공통 종료에 포함되므로 지면·장애물의 시간상수를 물리 주기의 두 배인 0.004초로 줄이고 감쇠비 1을 유지했다. 평면·높이장·돌·통나무·그루터기는 `RIGID_SOLREF = (0.004, 1.0)`을 쓴다. 낙엽은 기존 무른 접촉(`solref="-250 -25"`, 유효 질량 10 kg 근사)을 유지한다. 이 결정은 정강이 형상과 1 N 종료 기준을 유지한 상태에서 침투를 줄이기 위한 것이다. [scene.py 27–30행](scene.py#L27-L30) · [낙엽 102–109행](scene.py#L102-L109) · [지면·장애물 143–174행](scene.py#L143-L174) · [장면 기록 188행](scene.py#L188)

## 6. 장면과 평가 재현

1. **지형**은 [terrain_meta.json](../postfire_world/terrain_meta.json)과 `terrain_height.npy`를 읽는다. `H[iy,ix]`는 `(-10 + 0.1 ix, -10 + 0.1 iy)`의 높이다. 201×201 hfield의 중심은 (0,0), 반폭은 각각 10 m다. 높이는 `(H-min)/(max-min)`로 정규화하고 z 위치는 min, 높이 배율은 max−min으로 복원한다. `terrain_z`는 가장자리를 고정한 쌍선형 보간을 쓴다. [mdp.py 67–79행](../rl/fire_digger_rl/mdp.py#L67)
2. **장애물**은 `world_gt.json`의 돌·통나무·그루터기 각 8개와 선택적 낙엽 더미 2개다. x,y·반지름·길이·높이를 읽고 `yaw_deg`는 rad로 변환한다. 지면 정·동마찰 기준은 0.8/0.7이다. 낙엽은 0.6/0.5, 강성 2500 N/m, 감쇠 250 N·s/m다. MuJoCo에서 근사한 형상·마찰·접촉 계수를 결과에 남긴다.
3. **경사**는 높이 격자의 기울기 크기에 arctan을 취해 도로 바꾼다. `slope_deg`는 기본 반폭 0.5 m의 **11×11 정사각 창** 최댓값이다. 평가 구간은 `spawn_points.json`의 소수 첫째 자리 `max_slope_deg`로 고른다. 151개 중 14~15°는 22개, 19~20°는 30개다. [create_postfire_world.py 151–153행, 826–862행](../create_postfire_world.py#L826)
4. **배정**은 `spot_evaluation.py:55–76`의 `scenarios(points, 100, 116)`와 일치시킨다. 한 `random.Random(116)`으로 구간을 순회하고 각 후보 목록을 처음과 매 소진 시 섞는다. 구간마다 아래 명령을 순환한다. 초기 yaw는 `atan2(-y,-x) - atan2(vy,vx)`에서 회전 시 `copysign(π/2,wz)`를 빼고 모든 경우에 `uniform(-0.25,0.25)`를 더한다. **200건을 먼저 생성한 뒤** 작업자에게 배정한다. [spot_evaluation.py 19–24행, 55–76행](../rl/spot_evaluation.py#L55)
5. **초기 높이**는 출발점에 가장 가까운 격자 중심의 반경 0.6 m 원판에서 구한다. `z_root = max(원판 내 H 최댓값, 출발점 z) + 0.55 m`다. 몸통 속도와 roll·pitch는 0이다. 평가의 관절 초기값은 기본값 주변 ±0.2 rad, ±2.5 rad/s에서 한계 내 균등 추출한다. `flat_env_cfg.py:164–169`, `events.py:43–59`, [mdp.py 30–52행](../rl/fire_digger_rl/mdp.py#L30), [spot_evaluation.py 173–194행, 234–242행](../rl/spot_evaluation.py#L173) 참조.
6. **비교 조건**은 시행별로 저장해 각 후보에 재사용한다. 실효 마찰 목표 0.3~0.8, 몸통 질량 편차 ±2.5 kg, CoM 편차 x/z ±2 cm, y ±1 cm, 지연과 초기 관절 상태를 기록한다. Isaac과 난수 발생기가 다르므로 동일 시드만으로 각 물성의 일치까지 보장할 수 없다. [postfire_env_cfg.py 35–51행, 102–119행](../rl/fire_digger_rl/postfire_env_cfg.py#L102)

| 명령 순서 | vx (m/s) | vy (m/s) | wz (rad/s) |
|---|---:|---:|---:|
| forward | 0.4 | 0 | 0 |
| backward | -0.3 | 0 | 0 |
| turn_left | 0.35 | 0 | 0.4 |
| turn_right | 0.35 | 0 | -0.4 |
| diagonal | 0.35 | 0.15 | 0 |

물리 업데이트 직후 리셋 전에 첫 에피소드만 측정한다. 동시 종료 우선순위는 `fell_through`(z < −3.59 m), `body_contact`, `terrain_out_of_bounds`(x 또는 y 절댓값 > 9.4 m), `time_out` 순이다. 평지 시험에서는 맵 경계를 적용하지 않는다. 성공 조건은 20초 완주와 `mean(hypot(vx-cmd_vx, vy-cmd_vy)) ≤ 0.25 m/s`, `mean(abs(wz-cmd_wz)) ≤ 0.30 rad/s`를 모두 만족하는 것이다. [spot_evaluation.py 113–151행](../rl/spot_evaluation.py#L113) · [spot_report.py 28–29행, 77–78행](../rl/spot_report.py#L77) · [mdp.py 131–147행](../rl/fire_digger_rl/mdp.py#L131)

## 7. 단계별 검증

아래는 구현 후 통과 기준이다. 실패한 항목을 해결한 뒤 그 결과에 의존하는 실험을 진행한다.

| 단계 | 담당 | 시험과 판정 |
|---|---|---|
| 1 | Astra | 관절 12개와 모터 12개를 이름으로 유일하게 찾는다. 각 정책 축에 단독 +1을 넣으면 같은 이름의 목표각만 +0.2 rad 변하고 역변환이 일치한다. |
| 1 | Astra | 팔 고정, 갈퀴 질량, 몸통·전체 질량, CoM과 주관성을 5절과 대조한다. 행동 0에서 목표각이 q0이고 평지에서 기립을 유지한다. 하중에 따른 실제 각도 오차를 기록한다. |
| 1 | Astra | 수평 정지 시 중력은 (0,0,−1)이다. yaw +π/2에서 world +Y 속도는 관측 +X다. 양의 roll에서 중력 y는 음수다. 리셋 직후 이전 행동은 전부 0이다. |
| 1 | Astra | 지연 0, q=q0, dq=0에서 단일 +1 행동은 해당 축에 +12 N·m를 낸다. hip 포화 ±45와 무릎 표의 양 끝·중간값을 검사한다. |
| 1 | Claude | 지형만 대상으로 무작위 1,000점에서 아래 방향 레이와 `terrain_z`의 최대 절대 차이가 1 cm 이하다. 물체 중심 x,y는 GT와 일치하고 바닥은 지면에 닿거나 묻힌다. |
| 1 | Claude | 151점 모두 지면 z 및 저장된 최대 경사와 반올림 오차 내 일치하고 20° 이하다. 두 장면이 같은 로봇으로 로드된다. |
| 1 | Astra | 원본 정책으로 평지 전진·후진·좌회전·우회전을 매번 초기화해 각각 20초 실행한다. 네 명령 모두 6절 성공 조건을 통과해야 한다. 기본 자세·명목 질량·지연 0으로 먼저 검증한다. |
| 2 | 공동 | 200건의 출발점 인덱스·yaw·명령을 Isaac과 대조한다. 원본 정책의 경사·명령별 접촉 종료와 이탈 경향을 비교하고 차이가 큰 항목의 원인을 기록한다. |
| 2 | Astra | 동일 상태에서 보상 항목별 손계산과 구현 결과를 대조한다. PC A의 `params/env.yaml`과 가중치를 비교하고 공통 평가와 접촉 유예 진단을 따로 집계한다. |

**정책 단독 시험값**은 5.1 원본 파일의 `policy/data/0`부터 `7`까지를 float32 가중치와 편향으로 읽어 NumPy로 계산했다. 입력은 모두 0으로 두고 `obs[8]=-1`, `obs[9]=0.4`로 설정한다. 512·256·128 유닛의 ELU 은닉층과 선형 출력층을 통과한 결과다. 1단계에서 TorchScript 출력과 절대 오차 1e−4 이내로 대조한다. [train_postfire.py 114–132행](../rl/train_postfire.py#L114)

```text
[-1.044954,  0.413732, -0.064446,  1.052343,
  1.294894,  0.709368,  0.907891, -0.225898,
 -0.553128, -1.826702, -2.200563, -1.785132]
```

### 7.1 행동 0 기립과 관절 속성 검증 (2026-12-13)

MuJoCo 4.1.0에서 `flat_scene.xml`의 `home` 자세(z = 0.55 m, q = q0, 속도 0)로 시작했다. 총 질량 39.6674 kg, 지연 0, 행동 0으로 4절의 PD와 토크 한계를 매 2 ms마다 적용했다. 20초 동안 네 발만 지면에 닿았고 기립을 유지했다. 각도 오차는 `q - q0`이며 아래 범위는 해당 시점 네 다리의 최솟값과 최댓값이다.

[평지 지면 설정](scene.py#L174)의 `floor.solref`를 기존 기본값 `0.02 1`에서 [`0.004 1`](scene.py#L27-L29)로 바꾼 뒤 재측정했다. 새 지면에서 5초와 20초 모두 네 발의 실제 접촉 `solref`도 `0.004 1`이었다.

| 지면·시점 | 몸통 원점 z (m) | hx 오차 (rad) | hy 오차 (rad) | kn 오차 (rad) |
|---|---:|---:|---:|---:|
| 기존 지면 · Claude 교차 검토 (시점 미기록) | 0.377 | 미기록 | 약 −0.2 ~ −0.1 | 약 −0.56 ~ −0.44 |
| 기존 지면 · 5초 | 0.3777 | −0.0497 ~ +0.0626 | −0.2125 ~ −0.0956 | −0.5568 ~ −0.4370 |
| 기존 지면 · 20초 | 0.3803 | −0.0549 ~ +0.0731 | −0.1983 ~ −0.0843 | −0.5554 ~ −0.4196 |
| 새 지면 · 5초 | 0.3802 | −0.0551 ~ +0.0674 | −0.2040 ~ −0.0915 | −0.5476 ~ −0.4396 |
| 새 지면 · 20초 | 0.3828 | −0.0508 ~ +0.0749 | −0.1897 ~ −0.0815 | −0.5427 ~ −0.4278 |

새 지면에서 20초 시점의 몸통 수평 변위는 (−0.1847, −0.0203) m다. 하중으로 처진 각도는 관측 `[12:24]`에 그대로 반영한다. 정책의 기준각은 3절의 q0를 쓴다.

- **관절 감쇠와 마찰**. 5.1 `spot.usd`와 `prepare_spot.py`가 생성한 `spot_stowed.usda`의 회전 관절 12개를 OpenUSD로 조회했다. 각 관절에 기록된 감쇠는 `drive:angular:physics:damping = 1.5`이며 별도 armature·관절 마찰 속성은 지정하지 않았다. `spot_env.yaml:146–151,158–163`도 armature와 friction이 null이다. Lab의 명시적 PD는 시뮬레이터 드라이브 게인을 0으로 설정하고 토크 계산에서 Kd를 한 번 적용한다. 생성 MJCF의 12축 모두 `dof_armature`, `dof_damping`, `dof_frictionloss`가 0임을 확인했다. PC A의 런타임 기본값은 별도 대조 대상이다. [articulation.py 1742–1747행, 1759–1782행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/assets/articulation/articulation.py#L1742-L1782) · [actuator_pd.py 189–195행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/actuators/actuator_pd.py#L189-L195)
- **hx 가동 범위**. `spot.usda:2151–2152,2176–2177,2201–2202,2226–2227`의 네 축 모두 ±44.99999°다. 원본 float 값을 rad로 환산하면 ±0.785397964다. Menagerie의 ±0.785398 rad와 한쪽 끝값 차이가 3.64×10⁻⁸ rad 이내여서 원본 XML 값을 유지한다. `spot_arm.xml:108,129,150,171` 참조.
- **갈퀴 마찰**. 몸통에 고정한 `rake_0`도 `body_0`와 같은 `collision` 클래스를 사용한다. 갈퀴와 평면을 직접 접촉시켜 접촉점 4곳의 접선 마찰계수 0.7을 확인했다. [robot.py](robot.py#L52)

### 7.2 행동 0 기립 시 후방 이동과 전체 질량중심

7.1절의 새 지면(`floor.solref = 0.004 1`)에서 몸통 원점의 map 좌표를 2 ms마다 기록했다. 초기 yaw는 0이므로 −X가 뒤쪽이다. 몸통은 0.116초에 x = +0.000245 m까지 전진한 뒤 **0.158초**에 처음으로 출발점보다 1 mm 뒤에 도달했다. 높이가 최저점(0.416초, 0.344408 m)에 이르기 전부터 뒤로 움직였다. 1.746초에 x가 −0.201549 m로 가장 작았고 20초까지 약 1.69 cm 앞으로 돌아왔다. 대부분의 후방 변위는 초기 2초에 생겼다.

전체 CoM은 `data.subtree_com[model.body("body").id]`로 계산했다. 접지점 중심은 각 발의 실제 접촉점 x를 발별로 평균한 뒤 네 값을 동일 가중치로 평균했다. 아래 값은 모두 map 기준 m이며 차이는 전체 CoM x에서 접지점 중심 x를 뺀 값이다. 음수는 CoM이 접지점 중심 뒤에 있음을 뜻한다.

| 시점 | 몸통 x | 몸통 y | 전체 CoM x | 접지점 중심 x | 차이 |
|---|---:|---:|---:|---:|---:|
| 1초 | −0.130325 | −0.002699 | −0.088185 | −0.110497 | +0.022312 |
| 2초 | −0.195963 | −0.009186 | −0.151638 | −0.118176 | −0.033462 |
| 5초 | −0.193601 | −0.012544 | −0.149737 | −0.117360 | −0.032377 |
| 20초 | −0.184661 | −0.020340 | −0.140848 | −0.116504 | −0.024344 |

기존 지면에서 20초 후 몸통 x는 −0.189348 m, CoM과 접지점 중심의 x 차이는 −0.030542 m였다. 새 지면에서 후방 변위는 4.69 mm 줄었고 CoM은 접지점 중심에 6.20 mm 더 가까워졌다.

### 7.3 평가용 공개 API

한 환경마다 [PolicyIO](policy_io.py#L33)를 하나씩 만든다. `model`은 장면에서 로드한 `mujoco.MjModel`이다. 평가 중 상태는 `io.data`에서 읽는다. 한 모델의 질량·마찰을 바꾸면 같은 모델을 공유하는 환경 모두에 적용되므로 물성이 다른 환경은 별도 모델을 사용한다.

```python
from policy_io import PolicyIO

io = PolicyIO(model, policy_path, rng=rng)
io.reset(delays=(hip_delay, knee_delay), q=q, dq=dq, root_pose=root_pose)
obs = io.step(command, on_substep=record_contact)
```

- `PolicyIO(model, policy_path=POLICY_PATH, *, rng=None)`는 기본으로 `.assets/spot_policy.pt`를 CPU에 로드한다. `rng`는 NumPy `Generator`다. 생성 직후에는 `home` 자세와 지연 (0, 0)을 사용한다.
- `reset(*, delays=None, q=None, dq=None, root_pose=None) -> None`은 이전 행동을 0으로 지우고 다음 첫 목표로 지연 버퍼를 채운다. `delays`는 (hip, knee) 순으로 각각 0~4 물리 스텝이다. 생략하면 두 값을 독립 균등 추출하며 `io.delays`에서 확인한다. `q`와 `dq`는 3절 정책 순서의 길이 12인 절대값(rad, rad/s)이다. `root_pose`는 map 기준 `(x,y,z,qw,qx,qy,qz)`다. 생략한 상태는 `home`의 값을 쓴다. `io.q0`는 리셋 때 주입한 값과 독립적인 기본각이다.
- `step(command, *, on_substep=None) -> np.ndarray`는 몸통 기준 `(vx,vy,wz)`로 추론 1회, 물리 10스텝을 실행한다. 각 `mj_step` 직후 `on_substep(model, data)`를 호출하며 마지막에 `mj_forward`로 자세를 갱신한다. 접촉력은 콜백에서 즉시 집계한다. 반환값은 갱신된 `float32[1,48]` 관측이다. `io.a_prev`는 방금 적용한 원행동 12개다. 종료 판정과 다음 리셋은 호출자가 수행한다.

#### 접촉과 종료

`evaluate.py`의 임시 클래스 정의를 `from contacts import LinkContacts`로 교체하면 기존 콜백을 그대로 쓸 수 있다. 이때 기존 평가기가 자체적으로 관리하는 최근 3개 표본과 첫 접촉 링크도 유지할 수 있다. 모듈의 이력을 읽을 때는 매 시행 `io.reset` 직후 `contacts.reset()`과 `judge.reset()`을 호출한다.

- `contacts = LinkContacts(model)`의 `update(model, data)`는 매 물리 스텝 직후 호출한다. 반환값은 `contacts.force`와 같은 재사용 배열이다. 단위는 N이며 행 순서는 `body`, `uleg` 4개, `lleg` 4개, `foot` 4개다. 각 그룹은 fl, fr, hl, hr 순이다. `contacts.peak`는 최근 물리 3스텝의 링크별 합력 크기 최댓값 13개다.
- `contacts.first_contact_link`는 어느 물리 스텝에서든 종료 대상이 처음 1 N을 넘었을 때 그중 힘이 가장 큰 링크다. 정책 판정 시점에 이미 최근 3개 표본에서 빠졌을 수 있다.
- `judge = ContactJudge(flat=False)`의 `step(contacts.peak, xyz, tilt_deg)`는 정책 스텝 끝에 한 번 호출한다. `xyz`는 map 기준 몸통 위치(m), `tilt_deg`는 수직에서 기운 각도(°)다. `flat=True`면 맵 경계를 생략한다. 반환값 `Decision.reason`과 `stop_step`은 6절의 첫 공통 종료 사유와 1부터 센 정책 스텝이다. 종료 전에는 둘 다 `None`이며 이후 고정된다.
- 진단에서는 `first_leg_step`부터 50스텝을 더 관찰한다. 마지막 15스텝 모두 종료 대상 접촉이 없고 기울기가 30° 이하면 `diagnostic="window_complete", recovered=True`다. 조건 미달은 `False`다. 몸통 접촉·추락·이탈은 해당 정책 스텝에 진단도 종료한다. 20초에 창이 잘리면 `window_truncated`, 접촉 없이 완주하면 `no_contact`다. 관찰 부족과 회복 판정 비대상은 `recovered=None`이다. [Isaac 진단 코드](../rl/spot_terrain_evaluation.py#L103-L169)

#### 보상과 집계

```python
from rewards import Rewards

meter = Rewards(io, profile="spot")  # 환경마다 하나
io.reset(delays=(hip_delay, knee_delay), q=q, dq=dq, root_pose=root_pose)
meter.reset()
while True:
    obs = io.step(command, on_substep=meter.update)
    result = meter.step(obs)
    if result.decision.diagnostic is not None:
        break
```

공통 평가만 실행할 때는 `result.reason is not None`에서 멈춘다. `meter.update`는 내부에서 `LinkContacts.update`를 한 번 호출하고 같은 합력 배열을 반환한다. 기존 인스턴스를 `contacts=`로 넘긴 경우에도 중복 호출하지 않는다. `meter.step`에는 갱신된 관측 `[1,48]` 또는 `[48]`을 전달한다.

`RewardStep.raw`는 원값, `weighted`는 원값 × 가중치, `contribution`은 가중값 × 0.02초인 항목별 사전이다. `total`은 해당 스텝 기여 합계다. `decision`은 위의 `Decision`이다. `meter.common`은 공통 종료 스텝까지 포함한 항목별 누적 기여, `meter.grace`는 이후 추가 관찰 구간만의 누적 기여다. `flat=True`에서는 지면 높이를 0으로 둔다.

### 7.4 1단계 단위 검사와 TorchScript 대조

2026-12-13 Linux CPU에서 MuJoCo 4.1.0, NumPy 2.5.5, PyTorch 2.15.0+cpu로 실행했다. Torch 스레드는 1개다. [검사 코드](check_policy.py)

| 검사 | 결과 | 측정값 |
|---|---|---|
| 이름 매핑·역변환·초기 상태 주입 | 통과 | 12/12축에서 단독 +1 입력 시 해당 목표만 +0.2 rad, 나머지 0. 주입한 q·dq와 관측이 정책 순서로 일치 |
| 자세와 속도 부호 | 통과 | 수평 중력 (0,0,−1), yaw +π/2에서 world +Y 1 m/s가 몸통 +X 1 m/s, roll +π/2에서 중력 (0,−1,0) |
| 몸통 CoM 보정 | 통과 | 원점 정지, wz = 1 rad/s에서 몸통 CoM 속도 (0.001132, 0.093632, 0) m/s |
| 이전 행동·지연 | 통과 | 환경 2개 독립, 리셋 직후 이전 행동 12개 모두 0. 첫 목표로 버퍼를 채우고 hip 2·knee 4스텝 지연 확인 |
| PD와 hip 포화 | 통과 | 지연 0, q = q0, dq = 0에서 단독 +1 입력에 +12 N·m, hip 양방향 한계 ±45 N·m |
| 무릎 T(q) | 통과 | −2.7929, −1.52, −1.5, −0.2471 rad에서 각각 37.165077, 112.812984, 112.981252, 30.602500 N·m. 양방향 포화와 표 밖 끝값 확인 |
| 고정 팔·갈퀴·기립 | 통과 | 몸통 24.7751 kg, 전체 39.6674 kg. 손목 위치·갈퀴 치수·몸통 CoM과 주관성 일치, 20초간 발만 접촉 |
| TorchScript 원출력 | 통과 | `obs[8]=-1`, `obs[9]=0.4`, 나머지 0. 7절 기준 벡터 12개와 최대 절대 오차 **1.62287903×10⁻⁶** (허용 10⁻⁴) |

### 7.5 평지 관문

매 명령마다 `flat_scene.xml`의 `home`으로 초기화했다. 명목 질량, 지연 (0, 0), 초기 속도와 이전 행동 0으로 즉시 시작했다. 20초간 정책 1,000회, 물리 10,000스텝을 실행했다. 각 정책 스텝 끝의 몸통 기준 속도로 6절의 평균 오차를 구했다. 최종 위치는 map 기준 (x m, y m, yaw rad)이며 yaw는 ±π 범위다.

| 지면 floor.solref | 명령 | 20초 완주 | 종료 사유 | 평균 선속도 오차 (m/s) | 평균 yaw rate 오차 (rad/s) | 최종 위치 (x, y, yaw) |
|---|---|---|---|---:|---:|---|
| `0.004 1` | forward | 예 | `time_out` | 0.176564 | 0.041614 | (8.186825, 4.965588, 0.753101) |
| `0.004 1` | backward | 예 | `time_out` | 0.200187 | 0.051057 | (−3.380884, 0.972545, 0.315983) |
| `0.004 1` | turn_left | 예 | `time_out` | 0.175149 | 0.040504 | (0.956228, 0.982812, 1.282056) |
| `0.004 1` | turn_right | 예 | `time_out` | 0.183367 | 0.098643 | (−0.344567, −0.149028, 0.191373) |

**4/4 통과.** 네 명령 모두 선속도 오차 ≤ 0.25 m/s, yaw rate 오차 ≤ 0.30 rad/s를 충족했다. 전진 명령에서는 최종 y가 +4.966 m, yaw가 +0.753 rad였다. 속도 오차가 누적된 경로 편차는 별도로 해석한다.

### 7.6 재현 명령

저장소 루트에서 실행한다. 원본 자산이 없는 환경은 `python fetch_assets.py`를 로봇 생성 전에 한 번 실행한다.

```bash
source ~/venvs/fd_mujoco/bin/activate
cd isaac_sim/mujoco
python robot.py
python scene.py .assets/generated/spot_stowed.xml
python check_scene.py .assets/generated/spot_stowed.xml
python check_policy.py
```

개별 실행은 `python check_policy.py --only unit`, `--only torch`, `--only flat` 순이다. `unit`에 7.2절의 기립 측정이 포함된다.

### 7.7 원본 정책의 좌측 편향·전방 오프셋·저속 정지 (MuJoCo 측정, Isaac 확인 전)

아래 네 명령과 대칭화 실험은 7.5절과 같은 새 지면(`floor.solref = 0.004 1`)에서 측정했다. 원본 `spot_policy.pt`의 출력을 좌우 반사해 대조했다. 각 명령의 첫 1초(50스텝)를 제외하고 나머지 950스텝에서 몸통 기준 속도의 **부호 있는 평균**을 구했다. `Δwz = 평균 wz − 지령 wz`로 정의한다. [관측 순서](policy_io.py#L93) · [평지 시행 조건](check_policy.py#L184)

| 명령 | 평균 vx (m/s) | 평균 vy (m/s) | 평균 wz (rad/s) | 지령 wz (rad/s) | Δwz (rad/s) |
|---|---:|---:|---:|---:|---:|
| forward | +0.4854 | +0.0911 | +0.0395 | 0 | +0.0395 |
| backward | −0.1614 | +0.0794 | +0.0181 | 0 | +0.0181 |
| turn_left | +0.4309 | +0.1188 | +0.3816 | +0.4 | −0.0184 |
| turn_right | +0.4560 | +0.0551 | −0.3045 | −0.4 | +0.0955 |

네 명령 모두 `vy`가 양수다. 좌회전은 지령보다 0.0184 rad/s 느렸고 우회전은 0.0955 rad/s 느렸다. 좌우 회전 쌍의 평균 `(wz_left + wz_right) / 2`는 +0.0385 rad/s로 좌측 편향이 남는다.

**거울 변환 검증.** 몸통의 XZ 평면에 대한 반사를 `S = diag(1, −1, 1)`로 둔다. 선속도와 중력은 `S`를 곱하고, 각속도는 축벡터이므로 `det(S) S = diag(−1, 1, −1)`을 곱한다.

- 관측 앞 12개에서 부호를 바꾸는 0 기준 인덱스는 `[1, 3, 5, 7, 10, 11]`이다. 순서대로 vy, wx, wz, 중력 y, 지령 vy, 지령 wz다.
- 각 관절 블록과 행동에는 3절 정책 순서 기준으로 `[1,0,3,2, 5,4,7,6, 9,8,11,10]`을 적용한 뒤 첫 4개만 반전한다. 좌우 다리를 교환할 때 X축 회전인 hx는 부호가 바뀌고 Y축 회전인 hy·kn은 유지된다. 이 변환을 `M_a`라 하면 `M_a(q0) = q0`다. 따라서 상대각·관절속도·이전 행동과 새 행동에 같은 규칙을 쓴다.
- 전체 관측 변환을 `M_o`라 한다. 두 변환을 각각 두 번 적용하면 원래 값으로 돌아온다. 임의 자세 100개(시드 116)에서 좌우 교환한 네 발 위치와 거울 반사한 위치의 최대 차이는 0 m였다. 목표각도 `M_a(q0 + 0.2 a) = q0 + 0.2 M_a(a)`를 만족했다.

**원인 분리.** Claude의 교차 검사에서 좌우 다리의 질량·위치·관성·충돌 형상·마찰이 거울 대칭이었다. 고정 팔 링크 8개의 개별 질량은 0이고 `home`의 전체 CoM y는 −0.707 mm다. 몸통의 관성 곱과 CoM y를 0으로 둔 대조 모델에서도 편향이 유지됐다.

원본과 반사한 정책의 차이를 `mean(abs(π(o) − M_a(π(M_o(o)))))`로 계산했다. 두 측정 모두 지연 (0, 0)에서 원본 정책의 추론 직전 관측을 사용했고, 표본 구성만 다르다.

| 평균 절대 차이 | 명령 | 명령별 표본 구간 | 행동 성분 수 |
|---|---|---|---:|
| **0.4710** | forward (0.4, 0, 0), turn_left (0.35, 0, 0.4) | 각 리셋 직후부터 300 정책 스텝, 첫 1초 포함 | 2 × 300 × 12 = 7,200 |
| **0.4890** | 7.5절의 네 명령 | 각 20초 시행에서 첫 1초를 제외한 950 정책 스텝 | 4 × 950 × 12 = 45,600 |

기존 지면에서 같은 표본 구성의 평균 절대 차이는 각각 0.47(Claude), 0.4847이었다. 새 지면에서도 진단용으로 `π_sym(o) = (π(o) + M_a(π(M_o(o)))) / 2`를 적용했다. 매 스텝 대칭화한 행동을 다음 관측의 이전 행동으로 사용했다. 전진 시 평균 (vy, wz)는 (+0.091129 m/s, +0.039540 rad/s)에서 (−0.001236 m/s, +0.000549 rad/s)로 줄었다. 이 조건에서는 원본 정책의 좌우 비대칭이 전진 편향의 주된 원인으로 보인다.

**2단계 해석 규칙.** 원본 정책을 기준으로 같은 경사·시작 조건의 좌우 명령을 짝지어 비교한다. MuJoCo와 Isaac 간에는 **편향의 방향, 좌우 오차의 상대적 크기, 수정 전후 증감 추세만 비교한다**. 한쪽의 절대 오차값을 다른 쪽의 기대값이나 보정량으로 사용하지 않는다. 각 시뮬레이터의 주행 성공 판정에는 6절 기준을 적용한다.

대칭화는 원인 분리용으로만 쓴다. 새 지면에서 지령 −0.3 m/s에 대한 평균 vx는 원본 −0.1614 m/s, 대칭화한 정책 −0.0043 m/s였다. `policy_io.py`와 평가에는 원본 `spot_policy.pt`를 사용한다.

**전방 오프셋과 저속 정지.** 7.1절의 새 지면(`floor.solref = 0.004 1`)에서 원본 정책으로 vx 지령 11개를 각각 20초씩 실행했다. 매번 `home`으로 초기화하고 명목 질량, 지연 (0, 0), 지령 vy = wz = 0을 적용했다. 첫 1초를 제외한 950개 정책 스텝에서 `io.step(command)[0, 0]`의 평균을 구했다. 속도 단위는 m/s이며 `Δvx = 평균 vx − 지령 vx`다.

매 정책 스텝이 끝난 뒤 `mj_forward`로 갱신한 `data.contact`에서 발별 접촉 유무를 확인했다. 직전 스텝에 접촉이 없던 발이 접촉하면 착지 1회로 셌다. 첫 1초가 끝날 때의 접촉 상태를 이어 썼다. 표의 착지 수는 19초간 네 발의 최솟값~최댓값이다. 기존 지면 열은 Claude의 기록이며 ‘—’는 당시 미기록이다. 지면 설정만 기존 값으로 되돌려 대조한 결과, 평균 vx 11개가 소수 셋째 자리까지 일치했고 기록된 착지 수 범위도 모두 일치했다.

| 지령 vx | 새 지면 평균 vx | 새 지면 Δvx | 새 지면 발당 착지 수 | 기존 지면 평균 vx | 기존 지면 발당 착지 수 |
|---:|---:|---:|---:|---:|---:|
| −0.5 | −0.330 | +0.170 | 33 | −0.311 | — |
| −0.4 | −0.236 | +0.164 | 33 | −0.221 | — |
| −0.3 | −0.161 | +0.139 | 36~37 | −0.153 | 36~37 |
| −0.2 | −0.081 | +0.119 | 28~41 | −0.082 | — |
| −0.1 | +0.002 | +0.102 | 23~44 | −0.005 | 26~42 |
| 0.0 | −0.002 | −0.002 | 2~8 | +0.004 | 2~15 |
| +0.1 | +0.004 | −0.096 | 1~3 | +0.002 | 1~5 |
| +0.2 | +0.018 | −0.182 | 2~5 | +0.016 | 3~4 |
| +0.3 | +0.380 | +0.080 | 36~37 | +0.391 | 36 |
| +0.4 | +0.485 | +0.085 | 36 | +0.491 | 36 |
| +0.5 | +0.582 | +0.082 | 36 | +0.587 | — |

**저속 정지.** 새 지면에서도 +0.1과 +0.2 m/s에서 네 발이 모두 접촉한 표본 비율은 각각 98.7%, 94.5%였다. 두 지령에서 지속적인 보행이 나타나지 않았다. +0.3 m/s에서는 대각선 두 발만 접촉한 비율이 88.7%였고 발당 36~37회 착지했다. 시험한 전진 지령 중 +0.3 m/s부터 트롯이 나타났다. −0.1 m/s에서는 평균 vx가 +0.002 m/s였지만 평균 vy가 +0.064 m/s였고 발당 23~44회 착지해 저속 전진의 정지 상태와 구분된다.

**가설.** 새 지면에서 전진 +0.3~+0.5 m/s의 Δvx는 +0.080~+0.085 m/s, 후진 −0.5~−0.2 m/s의 Δvx는 +0.119~+0.170 m/s였다. 두 지면에 공통으로 나타나는 전방 오프셋이 전진 시 지령 초과와 후진 시 속도 부족을 함께 설명할 수 있다. 지면 강성을 바꿔도 오프셋과 저속 정지가 남았다. 정책 자체의 영향은 Isaac에서 확인해야 한다.

**검사 계획**

1. **PC A의 Isaac에서 정책 특성 확인.** 같은 원본 정책·평지·명목 하중·지연 (0, 0)으로 위 11개 지령을 각각 리셋 후 20초씩 실행한다. 첫 1초를 제외하고 Δvx와 발당 착지 수를 집계한다. 두 환경에서 보행 중 오프셋의 부호와 저속 정지·트롯 전환 구간이 함께 재현되는지 확인한다.
2. **MuJoCo에서 발 미끄럼과의 관계 확인.** 같은 지령별로 접지 중인 발의 지면 대비 접촉점 속도를 몸통 전후축에 투영한다. 부호 있는 평균과 절댓값 평균을 Δvx와 함께 기록한다. 발과 지면 사이의 실효 마찰만 바꿔 반복하고, 같은 지령과 보행 상태에서 미끄럼 변화에 따라 Δvx도 일관되게 변하는지 확인한다.

### 7.8 접촉 판정 대조와 유예 진단 (2026-12-13)

**공통 평가.** `results/` 아래 임시 평가본에서 기존 클래스 정의를 `from contacts import LinkContacts`로 교체하고 자산 기준 경로는 원본과 동일하게 유지했다. `python evaluate.py --out results/eval_original_s116_contacts`와 같은 인자로 원본 정책·새 지면·시드 116·정강이 절삭 0 mm·작업자 7개를 사용했다. 기준은 `results/eval_original_s116_rigid`다.

- `(band, trial)`로 대응시킨 200건에서 `reason`, 종료 스텝(`round(seconds / 0.02)`), `first_contact_link`가 **각각 200/200 일치**했다. `trials.csv`, `cases.csv`, `summary.csv`, `command_summary.csv`도 파일별로 바이트가 일치했다.
- 합성 접촉으로 법선 방향·갈퀴와 몸통의 벡터 합·자체 접촉 제외·미분류 예외·이력 초기화를 검사했다. 1 N 경계, 3개 표본 만료, 30° 경계, 마지막 15스텝 내 재접촉·기울기 초과, 즉시 종료와 관찰 창 잘림 검사도 통과했다.

| 경사 구간 | 시행 | 접촉 종료 | 이탈 | 추락 | 20초 완주 | 6절 성공 |
|---|---:|---:|---:|---:|---:|---:|
| 14~15° | 100 | 76 | 11 | 0 | 13 | 3 |
| 19~20° | 100 | 82 | 14 | 0 | 4 | 0 |
| 전체 | 200 | 158 | 25 | 0 | 17 | 3 |

**접촉 유예 진단.** 별도 실행에서 `evaluate.scenarios(points, 100, 116)`과 기준 `conditions.json`을 재사용했다. `evaluate._apply`로 시행별 물성을 설정하고 동일한 출발 자세에서 7.3절의 `Rewards` 루프를 실행했다. `ContactJudge`의 공통 종료 사유·종료 스텝과 그때까지의 첫 접촉 링크도 200건 모두 기준과 일치했다. 공통 접촉 종료 158건 중 21건은 몸통 접촉으로 즉시 종료했고, 나머지 137건에서 추가 관찰했다.

| 경사 구간 | 추가 관찰 | 1초 후 회복 | 1초 후 미회복 | 도중 몸통 접촉 | 도중 이탈 | 도중 추락 | 관찰 창 잘림 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14~15° | 67 | 17 | 13 | 36 | 1 | 0 | 0 |
| 19~20° | 70 | 18 | 16 | 25 | 11 | 0 | 0 |
| 전체 | 137 | 35 | 29 | 61 | 12 | 0 | 0 |

추가 관찰 137건 중 **35건(25.5%)**이 회복했다. 1초를 채운 64건만 분모로 두면 35/64다. 회복은 단기 자세 판정이며 공통 성공률 3/200에 더하지 않는다.

### 7.9 PostFire 보상 14항과 고정 상태 대조 (PC A 대조 전)

**설정 출처.** [postfire_env_cfg.py 172–189행](../rl/fire_digger_rl/postfire_env_cfg.py#L172-L189)은 [Isaac Lab 2.3.2 SpotFlatEnvCfg 297–329행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/flat_env_cfg.py#L297-L329)의 보상 구성을 상속한다. 발 높이는 저장소의 [mdp.py 67–91행](../rl/fire_digger_rl/mdp.py#L67-L91)으로 교체한다. 아래 설정 행은 [SpotRewardsCfg](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/flat_env_cfg.py#L187-L277), 수식 행은 [Spot mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/mdp/rewards.py#L32-L284) 기준이다. [RewardManager 145–157행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/managers/reward_manager.py#L145-L157)에 따라 정책 주기 0.02초를 한 번 곱한다.

**고정 상태.** [`python rewards.py`](rewards.py#L205)로 기본 `spot` 프로필을 검사한다. 몸통 기준 지령 (0.6, 0, 0.2), 선속도 (0.3, 0.4, 0.5), 각속도 (0.3, −0.4, 0.6), 중력 (0.3, 0.4, −√0.75)을 사용했다. fl_hx와 fl_kn의 상대각은 (0.3, 0.4), 속도와 행동 변화는 각각 (3, 4), 가속도는 (30, 40), 토크는 (6, 8)이다. 나머지 축은 0이다.

발 순서는 fl, fr, hl, hr이다. 지면 대비 높이 (0.2, 0.1, 0.1, 0.1) m, 수평 속력 (0.5, 0.2, 0.3, 0) m/s, 현재 공중 시간 (0.1, 0, 0, 0.1)초, 현재 접지 시간 (0, 0.2, 0.2, 0)초를 썼다. 직전 공중 시간은 (0.1, 0.1, 0.3, 0.3)초, 직전 접지 시간은 (0.3, 0.5, 0.3, 0.6)초다. fr·hl 발은 20 N, fl_lleg는 2 N으로 공통 종료는 `body_contact`다.

| 항목 | 설정 행 | 수식 행 | 가중치 | 손계산 원값 | 구현 원값 | 스텝 기여 |
|---|---:|---:|---:|---:|---:|---:|
| air_time | 189–198 | 32–59 | 5 | 0.1×2 + 0.2×2 | 0.600000 | +0.060000 |
| base_angular_velocity | 199–203 | 62–69 | 5 | exp(−0.4/2) | 0.818731 | +0.081873 |
| base_linear_velocity | 204–208 | 72–84 | 5 | exp(−0.5) | 0.606531 | +0.060653 |
| foot_clearance | 209–218 | 저장소 mdp.py 82–91 | 0.5 | exp(−0.2 tanh(1)) | 0.858714 | +0.008587 |
| gait | 219–230 | 87–179 | 10 | exp(−4×0.1²/0.1) | 0.670320 | +0.134064 |
| action_smoothness | 233 | 198–200 | −1 | √(3²+4²) | 5 | −0.100000 |
| air_time_variance | 234–238 | 203–214 | −1 | 0.08/3 | 0.026667 | −0.000533 |
| base_motion | 239–241 | 218–224 | −2 | 0.8×0.5² + 0.2×0.7 | 0.34 | −0.013600 |
| base_orientation | 242–244 | 227–234 | −3 | √(0.3²+0.4²) | 0.5 | −0.030000 |
| foot_slip | 245–253 | 237–251 | −0.5 | 0.2 + 0.3 | 0.5 | −0.005000 |
| joint_acc | 254–258 | 254–258 | −0.0001 | √(30²+40²) | 50 | −0.000100 |
| joint_pos | 259–267 | 261–270 | −0.7 | √(0.3²+0.4²) | 0.5 | −0.007000 |
| joint_torques | 268–272 | 273–277 | −0.0005 | √(6²+8²) | 10 | −0.000100 |
| joint_vel | 273–277 | 280–284 | −0.01 | √(3²+4²) | 5 | −0.001000 |

**14/14 통과.** 원값·가중값·스텝 기여 42개를 반올림 전에 비교했다. 최대 절대 오차는 1.78×10⁻¹⁵(허용 10⁻¹²), 스텝 기여 합계는 **0.187843961674**다.

- 지령이 하나라도 0이 아니거나 수평 속력이 0.5 m/s를 넘으면 이동이다. 이동 중 `air_time`은 각 발의 현재 공중·접지 시간 중 큰 값이 0.3초 미만일 때만 더한다. 정지 중에는 접지 시간에서 공중 시간을 빼고 ±0.3초로 제한한다. `joint_pos`는 정지 중 5배다.
- 발 접촉 시간은 [ContactSensor 417–445행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sensors/contact_sensor/contact_sensor.py#L417-L445)에 맞춰 매 2 ms 갱신한다. 접지와 공중 상태가 바뀔 때 직전 시간에 한 물리 주기를 더해 저장한다. 직전 시간은 분산 계산에서 0.5초로 상한을 두고 표본분산을 쓴다. `foot_slip`은 최근 세 표본 중 1 N 초과가 있었던 발의 수평 속력 합이다. 발 위치와 속도는 발 구 geom 중심으로 근사하며 지면 높이는 `spawn.terrain_z`로 보간한다.
- `joint_acc`와 `joint_vel`의 설정은 hip 8축을 지정하지만 위 Lab 수식은 `joint_ids`를 적용하지 않고 12축을 읽는다. 같은 동작을 구현했다. 가속도는 [articulation_data.py 772–781행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/assets/articulation/articulation_data.py#L772-L781)처럼 마지막 물리 스텝의 관절 속도 차분을 사용한다. 토크는 지연과 포화 적용 후의 모터 입력이다.
- [train_postfire.py 38–46행](../rl/train_postfire.py#L38-L46)과 [178–188행](../rl/train_postfire.py#L178-L188)에 따라 기본은 `spot`이다. `tracking`은 선속도·회전 추종 std를 0.6·1.0, gait 가중치를 5로 바꾼다. `rough`는 [rough_rewards.py 19–120행](../rl/fire_digger_rl/rough_rewards.py#L19-L120)의 지지면·장애물 기반 배율, 진행 방향에 따른 발 디딤, 높이 초과 배율 0.25와 자세 허용각 15°·6°를 적용한다. `yaw_tracking_std`가 있으면 마지막에 덮어쓴다. 세 프로필 모두 평지와 PostFire에서 같은 조건으로 60스텝씩 두 번 실행해 리셋 후 누적값 일치를 확인했다.

**정책 실행 집계.** 7.8절의 별도 실행 결과는 `results/eval_original_s116_contacts/reward_diagnostics.csv`에 저장했다. `common_*`은 공통 종료까지, `grace_*`는 추가 관찰 구간의 항목별 누적 기여다. 평균은 각 구간을 실제로 실행한 시행만 분모로 썼다. 누적 보상은 관찰 시간에 따라 달라진다.

| 구간 | 시행 수 | 정책 스텝 합계 | 누적 보상 합계 | 시행당 평균 |
|---|---:|---:|---:|---:|
| 공통 평가 | 200 | 56,026 | 14,571.234783 | 72.856174 |
| 유예 추가 관찰 | 137 | 4,825 | 708.035961 | 5.168146 |

**PC A 대조 전.** 학습 실행 폴더의 `params/env.yaml`이 이 PC에 없다. 대조 시 아래 항목을 확인한다.

1. 실제 활성 보상 이름·함수·가중치 14개, 프로필과 회전 std 덮어쓰기, 기본 추종 std와 선속도 배율.
2. 이동 임계값·모드 시간·정지 배율, gait 대각선 쌍·std·최대 오차, 발 높이 목표·std·tanh 계수·high_scale, 험지 자세 허용각.
3. 관절·몸통·발 선택자와 설치된 Lab 함수의 실제 관절 인덱싱, 센서 주기·이력 길이·발 시간 추적·법선력 임계값.
4. 물리 주기·decimation·에피소드 길이, 접촉 종료 링크, 추락·경계 조건과 이탈의 시간 초과 처리 여부. 유예 진단은 공통 보상과 별도로 유지한다.

[PC A 대조 체크리스트](../../../../Documents/Fire_Digger_공유/PC_A_대조_체크리스트.md) · [현재 PC의 공유 폴더](../../../../Desktop/Fire_Digger_공유/PC_A_대조_체크리스트.md)

### 7.10 MuJoCo PPO 파인튜닝 (2026-12-14)

#### 설정 근거

PC A 설치 기록은 `Fire_Digger_공유/히스토리/history/2026-12-12_1725_RL학습환경설정IsaacLab설치확인.md` 36행이다. 이번 PC의 `~/venvs/fd_mujoco`에 같은 **rsl-rl-lib 3.1.2**를 설치했다. [train.py](train.py)가 옵션을 처리하고 [train_ppo.py](train_ppo.py)가 RSL-RL의 ActorCritic, PPO, RolloutStorage를 직접 호출한다. 물리 작업자 관리와 로그 기록만 별도 루프에서 한다.

| 항목 | 적용값과 근거 |
|---|---|
| 네트워크 | Actor 48→512→256→128→12, critic 48→512→256→128→1. ELU, 관측 정규화 없음. [Lab 2.3.2 SpotFlatPPORunnerCfg 12–39행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/agents/rsl_rl_ppo_cfg.py#L12-L39). [rl_cfg.py 28–34, 141, 181행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py#L28-L34)의 scalar std, 기본 시드 42, 행동 clip 없음. |
| PPO | 위 Spot 설정 26–39행. γ 0.99, GAE λ 0.95, clip 0.2, 가치 손실 계수 0.5와 가치 클리핑, epoch 5, 미니배치 4, 최대 기울기 노름 1, adaptive, 목표 KL 0.01. [PostFire 설정 12–23행](../rl/fire_digger_rl/agents/rsl_rl_ppo_cfg.py#L12-L23)에서 24스텝, 3,000회, 저장 간격 100, 탐색 std 0.3, 초기 학습률 0.0003, 엔트로피 계수 0.001을 적용했다. |
| 업데이트 | 설치된 `rsl_rl/algorithms/ppo.py` 103–123, 143–191, 258–313, 376–413행. Adam, 전체 배치 advantage 정규화, timeout 시 γV 추가, 미니배치 정규분포 KL이 목표의 2배 초과이면 lr ÷1.5, 절반 미만이고 양수이면 ×1.5. 조정 한계 1e-5~1e-2. |
| 초기화·예열 | [train_postfire.py 104–141행](../rl/train_postfire.py#L104-L141), [216–262행](../rl/train_postfire.py#L216-L262). JIT의 2차원 weight와 bias 순서·형상을 검사해 actor에 복사하고 critic·std는 새로 만든다. 예열은 min(100, 이번 반복 수−1), actor·std 동결과 fixed 스케줄, 이후 초기 lr과 adaptive 복원. `rsl_rl/runners/on_policy_runner.py` 62–70행처럼 첫 에피소드의 경과 스텝을 0~999에서 무작위 배정한다. |
| 커리큘럼 | [postfire_env_cfg.py 50–73, 175, 202–208행](../rl/fire_digger_rl/postfire_env_cfg.py#L50-L73), [mdp.py 150–172행](../rl/fire_digger_rl/mdp.py#L150-L172). 0회 15°와 vx [−0.3,0.5], vy ±0.2, wz ±0.5. 300회 18°와 vx [−0.5,0.8], vy ±0.3, wz ±0.8. 800회 20°와 직전 범위 ×1.2. |
| 물성·출발 | [postfire_env_cfg.py 39–51, 98–141행](../rl/fire_digger_rl/postfire_env_cfg.py#L98-L141), [mdp.py 94–128행](../rl/fire_digger_rl/mdp.py#L94-L128). 환경별 startup에서 마찰, 질량 편차 ±2.5 kg, CoM x/y/z ±0.02/0.01/0.02 m를 고정한다. 리셋은 경사 이하 출발점에 xy ±0.2 m, yaw ±π, 반경 0.6+0.2 m 최고점 위 0.55 m. 월드 CoM 초기 속도 x/y/z ±0.5/0.3/0.2 m/s, 각속도 ±0.3/0.3/0.5 rad/s. [Lab events.py 43–59행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/mdp/events.py#L43-L59)처럼 기본각 ±0.2 rad의 양 끝을 관절 범위로 제한한 뒤 균등 추출하고 관절 속도는 ±2.5 rad/s로 둔다. |
| 명령·외란 | [Lab flat_env_cfg.py 59–65, 99–103, 113–134, 164–181, 284–293, 317–329행](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/flat_env_cfg.py#L59-L65). 재추출 10초, 정지 10%, heading 제어·관측 잡음 꺼짐. 10~15초 후 xy 속도에 ±0.5 m/s 외란. 물리 0.002초 ×10, 20초 1,000스텝. |
| 종료·보상 | [postfire_env_cfg.py 144–153행](../rl/fire_digger_rl/postfire_env_cfg.py#L144-L153), [mdp.py 131–147행](../rl/fire_digger_rl/mdp.py#L131-L147), [train_postfire.py 34–45, 176–188행](../rl/train_postfire.py#L176-L188), [rough_rewards.py 110–120행](../rl/fire_digger_rl/rough_rewards.py#L110-L120). 5·6절의 접촉·±9.4 m 이탈·z<−3.59 m 추락을 사용한다. 이탈은 기본 timeout이며 `--map_exit failure`이면 bootstrap하지 않는다. 프로필은 spot(기본), tracking, rough. |

#### 차이와 실험 옵션

- [vec_env.py](vec_env.py)에서 spawn 작업자마다 환경을 고정 배정하고 각 환경은 별도 모델·데이터·난수·지연 버퍼를 갖는다. `PolicyIO(model, None)`은 TorchScript를 로드하지 않는다. 중앙 actor가 `observe(command)`의 결과를 배치로 처리하고 작업자가 `advance(action, on_substep=rewards.update)`를 호출한다. `Rewards(..., weights=...)`는 프로필 적용 후 지정한 항목만 바꾼다. 훈련 로그에는 실제 훈련 종료까지의 보상과 길이를 기록한다. 유예 진단과 공통 평가의 별도 집계는 7.8절을 유지한다.
- **기본은 누적 반복 기준**이다. 같은 PPO 업데이트 수에서 전환을 비교하기 위한 선택이다. 새 범위는 다음 출발과 명령 추출부터 적용한다. 환경 8개라면 반복당 192표본과 미니배치 48개 표본이다. Isaac 2,048개는 49,152표본이다. `--curriculum samples`는 누적 14,745,600 / 39,321,600표본에 전환한다. 환경 8개 고정 시 76,800 / 204,800회여서 1,000회 실험으로는 경사 전환을 볼 수 없다. 반복을 맞춰도 표본 수와 학습 품질이 같다는 뜻은 아니다.
- Isaac의 재질 버킷과 링크별 차이는 로봇당 계수 하나로 근사한다. 기본 추출은 정지 [0.3/0.8,1], 운동 [0.3/0.7,1]에서 독립 추출 후 운동을 정지 이하로 제한한다. [evaluate.py 42–50, 95–105, 142–153행](evaluate.py#L95-L105)의 `set_friction_mode`를 공유한다. 새 학습의 기본값은 `static`이다. 재개 시에는 명시한 `--friction`, 체크포인트의 마찰 모드, `static` 순으로 적용한다. `static`의 실효 지면 마찰은 로봇 정지마찰 × 0.8이며 환경별 무작위 추출은 유지한다. 과거 운동마찰 조건을 재현하려면 `--friction dynamic`(로봇 운동마찰 × 0.7)을 명시한다. 외란 타이머는 환경 리셋 시 새로 뽑는다. 몸통 관성은 질량비로 근사한다. 1~7절의 지면·접촉 근사도 유지한다.
- **후보는 기본 비활성**이다. 이번 비교 대상은 아래 C1·C2·C3으로 확정했다. `rough` 대조군에서 후보마다 한 가지 설정만 바꾸고 시드·환경 수·학습률·평가 조건을 고정한다.

| 추가 옵션 예시 | 의미 |
|---|---|
| C1 `--linear_tracking_std 0.6` | 선속도 추종 척도를 1.0에서 0.6 m/s로 줄인다. 오르막 추종 개선이 목적이며 모든 지형의 `base_linear_velocity`에 적용한다. |
| C2 `--reward_weight gait=5` | gait 가중치를 10에서 5로 줄인다. `rough`의 `gait_scale`은 유지하고 `air_time_variance`도 그대로 둔다. |
| C3 `--contact_grace` | 다리 첫 접촉부터 최대 50스텝 더 진행한 후 종료한다. 회복 여부와 관계없이 창 완료는 접촉 종료다. 마지막 15스텝 무접촉·기울기 ≤30°이면 회복으로 집계한다. 몸통 접촉·추락·이탈은 즉시 종료하고 20초에 잘리면 timeout이다. |
| 보류 `--split_curriculum` | 800회에 경사만 20°로 늘리는 옵션이다. 이번 다섯 실행에서는 사용하지 않는다. |
| 제외 `--spawn_height` | 출발 착지는 평가 방식과 관련해 따로 검토한다. 다섯 실행 모두 기본 여유 0.55 m를 유지한다. |
| `--friction_range 0.7 0.7` | 지정하면 목표 실효 지면 계수를 [LO, HI]에서 직접 뽑고 선택한 모드의 지면 계수로 역산한다. 기본 Isaac 범위의 두 독립 추출과 구별한다. |
| `--mass_range -1.5 1.5` | 몸통 추가 질량 범위(kg). |
| `--reward_weight foot_slip=-1.25` | 14항의 최종 가중치 중 지정한 값만 교체한다. 서로 다른 이름으로 반복 가능하다. `--yaw_tracking_std`도 지원한다. |
| `--learning_rate 1e-5` | 소배치 점검용 초기 학습률. adaptive 스케줄은 유지한다. |

Claude의 2단계 6번 분석(`results/diag6_rewards_static`, seed 116, static)에서 오르막 명령에 미끄러진 시행은 오른 시행보다 rough 보상이 9.5% 낮았고, 진행 여부와 무관하게 나오는 gait가 보상 합의 약 45%였다. C1과 C2는 각각 이 두 관찰을 바탕으로 정했다.

`Rewards`와 `params/env.yaml`은 같은 `tracking_stds` 함수로 값을 결정한다. 선속도·회전 std 기본값은 spot과 rough가 (1.0, 2.0), tracking이 (0.6, 1.0)이다. 두 옵션의 기본 인자는 `None`이며, 지정한 축만 프로필 적용 뒤 양의 유한값으로 덮어쓴다. C1은 회전 std 2.0과 gait 가중치 10을 유지한다. 재개 시 체크포인트에 저장된 값보다 명령행의 명시값이 우선한다.

#### Mac M5 · 24 GB 실행

Apple Silicon Python 3.12를 쓴다. 이미 전용 환경이 있으면 생성은 생략한다. Mac arm64 대상으로 39개 패키지 의존성 해석을 확인했다. Mac 실기 측정은 남아 있다.

```bash
# 저장소 루트 또는 Mac 패키지를 푼 폴더
brew install python@3.12
python3.12 -m venv ~/venvs/fd_mujoco
source ~/venvs/fd_mujoco/bin/activate
cd isaac_sim/mujoco
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements-train.txt
python -m pip check
python fetch_assets.py
python robot.py
python scene.py .assets/generated/spot_stowed.xml
python check_scene.py .assets/generated/spot_stowed.xml
python check_policy.py
python rewards.py
python -m unittest -v test_train
python train.py --run_name smoke_ppo_b --reward_profile rough --seed 42 --num_envs 8 --workers 4 --critic_warmup 2 --max_iterations 5 --friction static
python evaluate.py --policy results/smoke_ppo_b/policy.pt --seed 116 --limit 10 --workers 2 --out results/eval_smoke_ppo_b --friction static
python train.py --run_name smoke_resume --resume results/smoke_ppo_b/model_4.pt --max_iterations 1 --friction static
```

실행마다 새 폴더 이름을 쓴다. 동일 시드 재현은 `smoke_ppo_b` 대신 `smoke_ppo_c`로 실행한다. 다른 터미널에서 같은 가상환경을 활성화하고 `isaac_sim/mujoco`에서 `python ../rl/spot_monitor.py --source mujoco`를 실행한다. 브라우저 주소는 `http://127.0.0.1:8765`다.

#### Mac 대조군과 C1·C2·C3 실행

`isaac_sim/mujoco`에서 순서대로 실행한다. **속도와 학습률을 확인한 뒤에만 본학습으로 넘어간다.** 모든 학습과 평가에 `--friction static`을 명시한다. 학습 시드는 42이고, 시드 차이를 측정하는 두 번째 대조군만 43이다. 평가 시드는 모두 116이다.

##### 1. 16·32환경 속도와 학습률 측정

각각 예열 5회와 PPO 15회를 실행한다. 두 실행은 환경 수와 작업자 수를 함께 바꾸므로 처리량은 조합별로 해석한다. 초기 학습률과 adaptive 설정은 그대로 둔다.

```bash
python train.py --run_name bench_16 --reward_profile rough --num_envs 16 --workers 4 --seed 42 --max_iterations 20 --critic_warmup 5 --friction static --curriculum iter
python train.py --run_name bench_32 --reward_profile rough --num_envs 32 --workers 8 --seed 42 --max_iterations 20 --critic_warmup 5 --friction static --curriculum iter
```

Linux에서 별도로 시험한 `smoke_s42_16`은 16환경·4작업자, 시드 42, rough, static, C3 유예, 예열 1회와 PPO 2회였다. 첫 actor 갱신(`iter=1`)의 Approx KL은 2.75, Clip 비율은 91.4%였다. 학습률은 3e-4에서 곧바로 하한 1e-5까지 내려갔고 `iter=2`에서도 같았다. 이 두 기록만으로 학습 정지나 원인을 단정할 수 없다.

아래 명령은 `benchmark.json`의 처리량과 `iterations.jsonl`의 예열 직후부터 마지막까지 학습률·Approx KL·Clip 비율을 출력한다. `iter`는 0부터 세므로 이번 첫 actor 갱신은 5다. 학습률은 각 반복의 마지막 값이다. 스케줄이 쓰는 미니배치 정규분포 KL과 전체 롤아웃 Approx KL은 계산 방식이 다르다.

```bash
python - <<'PY'
import json
from pathlib import Path

for n in (16, 32):
    folder = Path(f"results/bench_{n}")
    sps = json.loads((folder / "benchmark.json").read_text())["mean_sps"]
    rows = [json.loads(line) for line in (folder / "iterations.jsonl").read_text().splitlines()]
    ppo = [r for r in rows if r["schedule"] == "adaptive"]
    if [r["iter"] for r in ppo] != list(range(5, 20)):
        raise SystemExit(f"{folder} 예열 후 15회 기록을 확인하세요.")
    minutes = 1000 * n * 24 / sps / 60
    print(f"{folder}  mean_sps={sps:.1f}  1개 {minutes:.1f}분  5개 {5*minutes:.1f}분")
    print("iter  learning_rate  approx_kl  clip_fraction")
    for r in ppo:
        print(f'{r["iter"]:4d}  {r["learning_rate"]:13.6g}  {r["approx_kl"]:9.5f}  {r["clip_fraction"]:13.2%}')
    floor = sum(r["learning_rate"] == 1e-5 for r in ppo)
    print(f"하한 기록 {floor}/15회", "본학습 보류 · 사용자와 대책 결정" if floor == 15 else "")
PY
```

##### 2. 본학습 전 결정

- 두 실행의 `mean_sps`, 첫 갱신 KL·Clip 비율, 학습률 추이와 하한 기록 횟수를 남긴다. **예열 후 학습률이 1e-5에 계속 머물면 5개 본학습을 보류한다.** 후반에 하한에 머문 경우도 추이를 함께 검토한다. 측정 결과를 보고 사용자가 대책을 정한다. 변경할 값은 미정이다.
- 1,000회 예상 시간은 `1000 × N × 24 / mean_sps / 60`분이다. 5개 합계에 로드·저장·평가와 발열에 따른 여유를 더한다. 허용 시간 안에 5개를 마칠 수 있는 가장 큰 N을 고른다. 16환경이면 4작업자, 32환경이면 8작업자를 쓴다.
- 다섯 실행 모두 같은 환경 수·작업자 수·학습률 설정을 쓴다. 반복 기준 커리큘럼은 300회와 800회에 전환한다. 속도 시험은 예열 후 15회이므로 모니터에서 20회가 필요한 추세 판정은 보류된다.

##### 3. 대조군 2개와 후보 3개 학습

각각 원본 정책에서 시작해 예열 100회를 포함한 1,000회를 수행한다. **측정 결과와 학습률을 검토한 뒤** 아래 명령을 실행하고 선택한 환경 수를 입력한다. 아래 명령은 학습률을 따로 덮어쓰지 않는다.

```bash
(
  set -e
  printf '선택한 환경 수 (16 또는 32) > '
  read -r N
  case "$N" in
    16) W=4 ;;
    32) W=8 ;;
    *) echo '16 또는 32를 입력하세요.' >&2; exit 1 ;;
  esac
  common=(--reward_profile rough --num_envs "$N" --workers "$W" --max_iterations 1000 --critic_warmup 100 --friction static --curriculum iter)
  python train.py --run_name rough_s42    "${common[@]}" --seed 42
  python train.py --run_name rough_s43    "${common[@]}" --seed 43
  python train.py --run_name rough_c1_s42 "${common[@]}" --seed 42 --linear_tracking_std 0.6
  python train.py --run_name rough_c2_s42 "${common[@]}" --seed 42 --reward_weight gait=5
  python train.py --run_name rough_c3_s42 "${common[@]}" --seed 42 --contact_grace
)
```

##### 4. 같은 200건으로 평가

경사 구간당 100건씩 평가한다. C3의 유예는 학습에만 적용한다. 평가에서는 다섯 정책 모두 첫 공통 종료를 사용한다. 원본 기준은 기존 `results/eval_original_s116_static`을 사용한다. 재평가한 200건의 `cases.csv`, `conditions.json`, `trials.csv`, `summary.csv`, `command_summary.csv`가 기존 파일과 바이트 단위로 일치했다. 원본의 성공률은 5%, 생존율은 14%, 접촉 종료율은 70%, 이탈률은 16%다.

```bash
(
  set -e
  for run in rough_s42 rough_s43 rough_c1_s42 rough_c2_s42 rough_c3_s42; do
    python evaluate.py --policy "results/$run/policy.pt" --seed 116 --trials 100 --friction static --workers 4 --out "results/eval_$run"
  done
)
```

##### 5. 사전 판정 기준

- 주 지표는 20초 생존율, 주행 성공률, 오르막 명령에서 내리막으로 끝난 비율이다. 마지막 지표는 직진·후진·대각 명령 중 오르막에 해당하는 시행만 분모에 넣고 건수를 함께 쓴다.
- 각 지표에서 `Δ = 후보 − rough_s42`, 시드 차이는 `|rough_s43 − rough_s42|`로 계산한다. 단위는 %p다. **|Δ|가 시드 차이와 평가 오차를 모두 엄격히 초과할 때만 효과로 본다.** 하나라도 같거나 작으면 ‘차이 없음’으로 기록한다. 생존율·성공률은 양수, 내리막 종료율은 음수가 개선이다.
- 200건에서 생존율 14% 부근의 이항 오차는 약 ±5%p다. 이 값을 200건 비교의 사전 기준으로 쓴다. 오르막 부분집합은 실제 분모에 따른 오차를 별도로 확인한다. 두 시드 차이는 변동 폭의 참고치다. 반복 출발점을 고려해 모니터의 군집 신뢰구간과 Holm 보정 결과도 함께 본다.
- C3는 다리 접촉 후 최대 50스텝 동안 정상 보상이 계속 들어간다. 개선이 나타나도 회복 학습 효과와 종료 지연 효과를 분리할 수 없다.

##### 실행 기록과 재개

- `results/<run>/params/env.yaml`에는 최종 14항 가중치·단계·옵션·각 환경의 실제 물성, `agent.yaml`에는 PPO·버전·예열·실행 설정을 쓴다. TensorBoard, `iterations.jsonl`, `benchmark.json`, `training.json`은 모니터와 재현에 쓴다.
- `model_N.pt`는 0부터 센 N번 업데이트 직후의 학습 상태다. 저장 주기 100회, 예열 끝과 실행 끝에도 저장한다. 같은 시점의 최신 actor는 `policy.pt`로 갱신한다. `--resume`은 다음 반복에서 optimizer·lr·시드 설정·누적 표본 수를 이어받으며 기존 설정을 명시 옵션으로 재정의할 수 있다. 이미 마친 예열은 반복하지 않는다. `--max_iterations`는 이번에 추가할 반복 수다. 에피소드와 물리 상태는 새로 초기화하므로 중단 없이 실행한 경우와 궤적까지 같지는 않다.

#### PC A에서 동일한 TorchScript 시험

이 파일은 정책 관측 48개를 받아 결정론적 행동 12개를 출력한다. [기존 평가 진입점 308–314행](../rl/train_postfire.py#L308-L314)은 원본 위치를 고정하므로, 원본을 유지하고 [eval_isaac_jit.py](eval_isaac_jit.py)로 후보 경로를 직접 지정한다. [spot_evaluation.py 54–76, 189–218, 232–276행](../rl/spot_evaluation.py#L189-L276)의 고정 명령 평가만 사용한다. `--baseline`은 선택 사항이다. PC A에서 준비한 월드와 로봇, 후보 파일의 실제 경로를 사용한다. 아래는 저장소 루트에서 사람이 실행한다.

```bash
"$HOME/IsaacLab/isaaclab.sh" -p "$PWD/isaac_sim/mujoco/eval_isaac_jit.py" --headless --device cuda:0 \
  --policy "$HOME/Downloads/policy.pt" --step 1000 --trials 100 --seed 116 \
  --baseline "$PWD/isaac_sim/rl/.assets/spot_policy.pt" \
  --out "$HOME/fire_digger_rl_logs/rsl_rl/spot_postfire/mujoco_rough_s42"
```

#### 짧은 검증 결과

다음 B·C·D와 소배치 학습률 시험은 정지마찰 확정 전의 운동마찰 측정값이다.

Linux CPU 8코어, RAM 7.6 GiB. B·C는 다른 7작업자 진단과 동시에, D와 16환경 시험은 해당 진단 종료 후 측정했다. Python 3.12.3, torch 2.15.0+cpu, MuJoCo 4.1.0, NumPy 2.5.5. `rough`, dynamic, seed 116, 8환경 × 24스텝 × 5회, 예열 2회와 PPO 3회다.

| 검증 | 결과 |
|---|---|
| 원본 이식 | 8×48 선형 탐침의 최대 절대 오차 0, 허용 1e-4. 원본 SHA-256은 8절과 일치했다. |
| 예열·학습 | 예열 중 actor와 std 변화 0. 이후 actor 최대 변화 0.00197270792. |
| 반복 재현 | B·C 첫 value loss 2.5093324542045594, surrogate −2.819579094648361e−7. 시간·메모리 외 5회 기록 모두 동일했다. |
| 처리량·메모리 | B 960표본/6.236초 = 153.94 sps, C 960표본/6.351초 = 151.16 sps. 매 반복 직후 부모와 자식의 RSS 합계 최댓값은 각각 1,463.94 / 1,466.50 MiB. 공유 메모리 중복 포함, 초기 로드 순간의 최고치는 제외한다. |
| 진단 종료 후 | D는 같은 설정에서 960표본/2.233초 = 429.86 sps, 1,469.98 MiB였다. 환경 수만 16개로 바꾸자 1,920표본/3.115초 = 616.28 sps, 1,800.38 MiB였다. 16환경은 반복당 표본이 두 배이므로 1,000회에 약 10.4분이 걸리는 속도다. |
| 내보내기 | 공유 ELU의 반복을 유지해 재로드 후 actor와 최대 오차 0. 1×48 및 200×48 배치 출력 형상 확인. |
| 평가 | `--limit 10`은 앞쪽 15° 구간만 실행했다. 10건 모두 기록, 주행 성공 0, 생존 1, 접촉 9, 이탈·추락 0. 파일 호환성 검사이며 성능 검증은 200건으로 한다. |
| 재개 | model_4.pt에서 1회 추가해 model_5.pt, 누적 1,152표본, 예열 0, actor 변화 0.000432305. |
| 설정 | `test_train.py` 7개 통과. 독립 1회 훈련으로 C1의 선속도 std 0.6·회전 std 2.0, 복수 가중치, 마찰·질량 각각의 최종 YAML을 확인했다. 프로필 기본값·재개·잘못된 std·단계·유예·맵 이탈도 검사했다. |
| C1 손계산 | 7.9절 상태에서 오차 0.5 m/s, 원값 exp(−0.5/0.6) = 0.434598209, 가중값 2.172991043, 스텝 기여 0.043459821. 나머지 13항은 rough와 동일했다. |
| C2 손계산 | 같은 상태에서 `gait_scale=0.35`일 때 원값 0.35 × exp(−0.4) = 0.234612016, 가중값 1.173060081, 스텝 기여 0.023461202. 실제 환경에서도 배율 0.35일 때 C2의 gait 기여만 절반이 됐다. |
| 정지마찰 대조 | 네 학습 실행의 환경 32개와 별도 평가 10건에서 실효 마찰 = 로봇 정지마찰 × 0.8을 확인했다. |
| 네 실행 조건 대조 | 이전 계획(시드 116)의 대조군과 C1·C2·C3을 Linux에서 각각 1회 실행했다. 실제 예열은 0회다. 환경 8개의 초기 물성은 동일했고 저장된 `env.yaml`에서 C1은 선속도 std, C2는 gait 가중치(지정값과 최종값), C3는 접촉 유예만 달랐다. |
| 회귀 검사 | 평지 4/4, 기존 정책 기준 벡터 최대 오차 1.62287903e−6, 고정 보상 14항 최대 오차 1.78e−15. 모니터 테스트 27개 통과. |

**소배치 주의.** 첫 actor 갱신의 전체 롤아웃 Approx KL은 3.46276, Clip 비율 97.40%였다. 학습률만 1e-5로 바꾸면 0.06397, 67.19%였다. 두 실행 모두 다섯 번째 반복의 Clip 비율은 60.94%였다. 환경만 16개로 늘린 시험은 첫 갱신 2.72843과 94.79%, 마지막 0.04007과 42.97%였다. 모니터의 Approx KL은 업데이트 전후 동일 행동 표본에서 계산하며 RSL-RL 스케줄이 사용하는 미니배치 정규분포 KL과 다르다. 5회 결과만으로 장기 안정성이나 학습률을 확정할 수 없다. 현재 계획에서는 Mac에서 두 조합의 속도와 학습률 추이를 먼저 확인한다.

**정지마찰 명령 검증 (Linux CPU, 2026-12-14).** 위 1단계와 같은 조건으로 원본에서 시작했다. 아래 수치는 Linux에서 측정했으며 Mac의 환경 수와 학습률은 미정이다. 두 실행 모두 예열 후 매 반복 끝의 학습률이 하한이었다. actor 가중치는 두 실행 모두 변했다.

| 환경·작업자 | mean_sps | 첫 actor Approx KL | 첫 Clip 비율 | 학습률 1e-5 기록 | 결과 폴더 |
|---|---:|---:|---:|---:|---|
| 16·4 | 579.8 | 2.39724 | 91.15% | 15/15 | `results/bench_linux_16` |
| 32·8 | 671.9 | 4.12533 | 97.01% | 15/15 | `results/bench_linux_32` |

## 8. 원본과 줄 번호 기준

행 번호는 빈 줄을 포함해 1부터 센다. Isaac Lab은 [v2.3.2, 37ddf626](https://github.com/isaac-sim/IsaacLab/tree/37ddf626871758333d6ed89cf64ad702aef127d0/source) 기준이다.

- NVIDIA Isaac Sim 5.1 [spot_env.yaml](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Samples/Policies/Spot_Policies/spot_env.yaml) · [spot_policy.pt](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Samples/Policies/Spot_Policies/spot_policy.pt) · [spot.usd](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Robots/BostonDynamics/spot/spot.usd)
- 관절 순서 교차 확인용 [NVIDIA 6.1 spot_physx_IO_descriptors.yaml](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/Samples/Policies/Spot_Policies/spot_physx_IO_descriptors.yaml) · [Menagerie spot_arm.xml, 526cc497](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/boston_dynamics_spot/spot_arm.xml#L99-L185)
- Lab 환경과 로봇 [flat_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/flat_env_cfg.py#L48-L106) · [spot.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_assets/isaaclab_assets/robots/spot.py#L151-L180) · [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L74) · [events.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/mdp/events.py#L43-L59) · [rl_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py#L181)
- [Lab 코어](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2/source/isaaclab/isaaclab)에서 `envs/mdp/{observations,terminations}.py`, `envs/mdp/commands/velocity_command.py`, `envs/mdp/actions/{actions_cfg,joint_actions}.py`, `managers/action_manager.py`, `assets/articulation/{articulation,articulation_data}.py`를 참조했다.
- 구동 [actuator_pd.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/actuators/actuator_pd.py#L335-L451) · [actuator_base.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/actuators/actuator_base.py#L372-L381) · [linear_interpolation.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/utils/interpolation/linear_interpolation.py#L64-L85) · [circular_buffer.py](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py#L135-L141)

| 원본 | SHA-256 |
|---|---|
| spot_env.yaml | `397440818604ca7cf0cb79c6012325f2bba292029ad0c2d5df5fd64b531d2dbc` |
| spot_policy.pt | `d95d675e8b080d5c84a2a2779d165ff7ecd3e34d24b233c083242e615a3d589a` |
| spot_arm.xml | `21dc1937f9c926162020616429d4b330ace498d8d09a70a19a4082baf07378cb` |
