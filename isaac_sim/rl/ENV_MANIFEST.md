# Fire_Digger Mountain Hierarchical RL — ENV_MANIFEST

## 1. 환경 구분 (개발 PC vs 학습/시뮬레이션 타겟 GPU 노트북)

| 구분 | 항목 | 값 |
| :--- | :--- | :--- |
| **코드 개발·단위검증 PC** | Host / OS | `soeun-16Z90Q-EA7WK` / Ubuntu 24.04 (x86_64) |
| | Python / PyTorch | Python 3.12.3 / `torch 2.15.0+cpu`, `numpy`, `pytest` |
| | GPU / Isaac Lab | `nvidia-smi` 미설치, `~/IsaacLab` 미설치 (CPU 로직·신경망·JIT 검증 전용) |
| **학습·시뮬레이션 타겟 PC** | GPU / VRAM | **NVIDIA GeForce RTX 5060 (8 GB VRAM)** |
| | 시뮬레이터 / 프레임워크 | **Isaac Sim 5.1** / **Isaac Lab 2.3.2** (`~/IsaacLab`, `./isaaclab.sh -p`) |
| | 네임스페이스 | 신규 `isaaclab` (`isaaclab`, `isaaclab_tasks`, `isaaclab_rl`) — 구형 `omni.isaac.lab` 미사용 |
| | RL 라이브러리 | `rsl_rl` (Isaac Lab 내장 가상환경 `_isaac_sim/python.sh`) |

---

## 2. 대상 로봇 및 실제 산지 맵 사양

### 대상 로봇: Boston Dynamics Spot + 접힌 Spot Arm & 4발 갈퀴
- **생성 스크립트:** `isaac_sim/rl/prepare_spot.py` → `isaac_sim/rl/.assets/spot_stowed.usda`
- **자유도:** 보행 다리 **12-DOF** (`fl/fr/hl/hr` × `hx/hy/kn`), 팔·갈퀴는 주행 중 STOW 자세로 몸통에 질량·관성 합산
- **합산 질량 / 기본 지상고:** `24.775 kg` (갈퀴 `0.6 kg` 포함) / 목표 기본 지상고 **`h_target = 0.55 m`**
- **PD 제어:** 물리 `200 Hz` (`dt = 0.005 s`), 하위 정책 `50 Hz` (`decimation = 4`), 상위 정책/FSM `10 Hz` (하위 5스텝당 1회)
- **질량 / CoM 도메인 무작위화:** 베이스 추가 질량 `+0.0 ~ +4.5 kg` (2차 무부하 `0 kg` ~ 3차 소화용수 2~3 L + 탱크·펌프·노즐 만수 대비), 후방 탱크 편심 CoM `x ∈ [-0.15, +0.05] m, y ∈ [-0.03, +0.03] m, z ∈ [-0.02, +0.06] m` (`docs/PRD.md FR-SIM-04` 정합)
- **명령 속도 범위 (`depth_avoid_nav.yaml` 정합):** `vx ∈ [-0.5, 0.8] m/s`, `vy ∈ [-0.3, 0.3] m/s`, `wz ∈ [-0.8, 0.8] rad/s` (커리큘럼 최종 단계 `1.2×` 확장 지원)

### 실제 산지 맵 (`isaac_sim/postfire_world_refined/`)
- **영역:** `20 × 20 m` (`[-10, 10] m`, `terrain_height.npy` `201×201` @ `0.1 m`), 고도 `-2.59 ~ +2.70 m`
- **경사:** 평균 `14.68°`, 최대 **`24.3°`** (설계 상한 `25°`)
- **장애물 구성 (`world_gt.json` / `collision_mesh.usd`):**
  - 바위 8개 (노출 높이 `0.07 ~ 0.19 m`, 반경 `0.28 ~ 0.52 m`) → 하위 정책 돌파 영역 (`≤ 0.22 m`)
  - 통나무 8개 (반경 `0.123 ~ 0.188 m`, 길이 `0.95 ~ 2.48 m`) → 하위/상위 경계 영역
  - 그루터기 8개 (`low` 4개: 높이 `0.36 ~ 0.39 m`, `tall` 4개: 높이 `0.68 ~ 0.83 m`) → 상위 정책 회피 영역 (`> 0.25 m`)
  - 낙엽 더미 2곳 (`litter_collision.usd`, 마찰 `0.6/0.5`, compliant `2500 N/m`, `250 N·s/m`)

---

## 3. VRAM 기반 `num_envs` 자동 산정 및 스모크 테스트 규칙

`scripts/train_phase.py` 시작 시 `nvidia-smi` / `torch.cuda.get_device_properties(0)`로 가용 VRAM을 자동 감지합니다.

| 가용 VRAM | 자동 기본 `num_envs` | RTX 5060 8GB 적용 |
| :--- | :---: | :---: |
| `>= 24 GB` | `4096` | - |
| `12 ~ 16 GB` | `2048` | - |
| **`8 ~ 10 GB`** | **`1024`** | **기본값 `1024` (스모크 테스트 OOM 발생 시 `512`로 자동/수동 하향)** |

### 사전 스모크 테스트 (본격 학습 전 필수)
```bash
./isaac_sim/rl/run_spot.sh mountain-smoke
# 내부 실행: train_phase.py --phase 1 --num_envs 1024 --max_iterations 10 --headless --smoke
```

---

## 4. 시스템 환경 보호 (Strict Guardrail)
- `~/.bashrc`, `~/.profile`, 시스템 전역 Python 패키지를 수정하지 않습니다.
- `run_spot.sh` 및 `scripts/*.py`는 실행 직전 `PYTHONPATH`, `ROS_DISTRO`, `AMENT_PREFIX_PATH` 등 ROS 2 환경변수를 학습 프로세스 내부에서만 `unset`하여 Isaac Lab 격리 인터프리터(`./isaaclab.sh -p`)와 충돌하지 않도록 보장합니다.
