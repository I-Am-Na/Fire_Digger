#!/usr/bin/env bash
# PostFire Spot 학습, 자동 평가, 재생과 체크포인트 영상 저장을 지원한다.
# prepare_spot.py로 만든 고정 팔 모델과 train_postfire.py, play_postfire.py를 사용한다.
# monitor는 macOS·Linux의 Python에서 Isaac Lab과 MuJoCo 결과를 읽는다.
# 기본 맵은 postfire_world_refined이고 FIRE_DIGGER_WORLD_DIR로 다른 맵 폴더를 선택할 수 있다.
# curriculum: 평지→경사 0~25°→혼합→실제맵 자동 커리큘럼(+2~4 kg 하중), 대시보드 http://127.0.0.1:8770
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
mode="${1:-train}"
if (( $# )); then shift; fi
case "$mode" in
    smoke) set -- "$root/train_postfire.py" --num_envs 64 --max_iterations 5 --critic_warmup 2 --run_name smoke --eval_trials 5 "$@" ;;
    train) set -- "$root/train_postfire.py" --headless "$@" ;;
    evaluate)
        directory="$(realpath "${1:?평가할 학습 로그 폴더를 지정하세요}")"
        shift
        set -- "$root/train_postfire.py" --headless --evaluate "$directory" "$@"
        ;;
    video)
        source_path="$(realpath "${1:?영상으로 만들 학습 로그 폴더 또는 체크포인트를 지정하세요}")"
        shift
        set -- "$root/train_postfire.py" --headless --video_from "$source_path" "$@"
        ;;
    tensorboard)
        exec "$lab/_isaac_sim/python.sh" -m tensorboard.main \
            --logdir "$HOME/fire_digger_rl_logs/rsl_rl/spot_postfire" --host 127.0.0.1 --port 6006 "$@"
        ;;
    monitor)
        python="${SPOT_MONITOR_PYTHON:-$lab/_isaac_sim/python.sh}"
        if [[ -z "${SPOT_MONITOR_PYTHON:-}" && ! -x "$python" ]]; then
            python=python3
            if [[ -z "${VIRTUAL_ENV:-}" && -x "$HOME/venvs/fd_mujoco/bin/python" ]]; then
                python="$HOME/venvs/fd_mujoco/bin/python"
            fi
        fi
        exec "$python" "$root/spot_monitor.py" "$@"
        ;;
    play) set -- "$root/play_postfire.py" "$@" ;;
    # ── 산지 계층적 강화학습 (Spot + 접힌 팔/갈퀴, RTX 5060 VRAM 자동 산정) ──
    mountain-smoke)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/train_phase.py" --phase 1 --smoke --headless "$@"
        ;;
    mountain-phase1)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/train_phase.py" --phase 1 --headless "$@"
        ;;
    mountain-phase2)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/train_phase.py" --phase 2 --headless "$@"
        ;;
    mountain-phase3)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/train_phase.py" --phase 3 --headless "$@"
        ;;
    mountain-phase4)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/train_phase.py" --phase 4 --headless "$@"
        ;;
    mountain-eval)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/eval_cutoff.py" --headless "$@"
        ;;
    mountain-export)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        python="${ISAACLAB_PYTHON:-$lab/_isaac_sim/python.sh}"
        [[ -x "$python" ]] || python=python3
        exec "$python" "$root/scripts/export_deploy.py" "$@"
        ;;
    mountain-pipeline)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        ckpt_dir="$root/checkpoints"
        echo "=== [1/6] OOM Smoke Test (Phase 1, 10 iters) ==="
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/train_phase.py" --phase 1 --smoke --headless "$@")
        echo "=== [2/6] Phase 1 학습 + Cutoff 평가 ==="
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/train_phase.py" --phase 1 --headless "$@")
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/eval_cutoff.py" --phase 1 --low_ckpt "$ckpt_dir/phase1_best.pt" --headless)
        echo "=== [3/6] Phase 2 학습 + Cutoff 평가 ==="
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/train_phase.py" --phase 2 --init_ckpt "$ckpt_dir/phase1_best.pt" --headless "$@")
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/eval_cutoff.py" --phase 2 --low_ckpt "$ckpt_dir/phase2_best.pt" --headless)
        echo "=== [4/6] Phase 3 학습 + Cutoff 평가 (+ 실제 postfire_world_refined 평가) ==="
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/train_phase.py" --phase 3 --init_ckpt "$ckpt_dir/phase2_best.pt" --headless "$@")
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/eval_cutoff.py" --phase 3 --low_ckpt "$ckpt_dir/phase3_low_level_final.pt" --headless)
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/eval_cutoff.py" --phase 3 --low_ckpt "$ckpt_dir/phase3_low_level_final.pt" --real_map --headless || true)
        echo "=== [5/6] Phase 4 상위 주행 학습 + Cutoff 평가 ==="
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/train_phase.py" --phase 4 --low_ckpt "$ckpt_dir/phase3_low_level_final.pt" --headless "$@")
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/eval_cutoff.py" --phase 4 --low_ckpt "$ckpt_dir/phase3_low_level_final.pt" --high_ckpt "$ckpt_dir/phase4_high_level_final.pt" --headless)
        echo "=== [6/6] Phase 5 FSM 통합 평가 + TorchScript 배포 아티팩트 내보내기 ==="
        (cd "$lab" && ./isaaclab.sh -p "$root/scripts/eval_cutoff.py" --phase 5 --low_ckpt "$ckpt_dir/phase3_low_level_final.pt" --high_ckpt "$ckpt_dir/phase4_high_level_final.pt" --headless)
        exec "$lab/_isaac_sim/python.sh" "$root/scripts/export_deploy.py" \
            --low_ckpt "$ckpt_dir/phase3_low_level_final.pt" \
            --high_ckpt "$ckpt_dir/phase4_high_level_final.pt"
        ;;
    # ── 평지 → 경사 0~25° → 혼합 → 실제맵 커리큘럼 (Spot+팔·갈퀴, +2~4 kg 하중, model_8k.pt 시작) ──
    curriculum)
        exec python3 "$root/scripts/curriculum_pipeline.py" "$@"
        ;;
    curriculum-dashboard)
        exec python3 "$root/curriculum_dashboard/server.py" "$@"
        ;;
    curriculum-play)  # 학습된 정책을 Isaac Sim 창에서 키보드로 조종
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/curriculum_teleop.py" "$@"
        ;;
    spot-vision-phase1)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/train_spot_vision.py" --phase 1 --headless "$@"
        ;;
    spot-vision-phase2)
        unset PYTHONPATH ROS_DISTRO AMENT_PREFIX_PATH COLCON_PREFIX_PATH
        set -- "$root/scripts/train_spot_vision.py" --phase 2 --headless "$@"
        ;;
    *) echo "Usage: $0 [smoke|train|evaluate|video|play|tensorboard|monitor|mountain-smoke|mountain-phase1..4|mountain-eval|mountain-export|mountain-pipeline|spot-vision-phase1|spot-vision-phase2|curriculum|curriculum-dashboard|curriculum-play] [options]" >&2; exit 2 ;;
esac
world="$(realpath -e -- "${FIRE_DIGGER_WORLD_DIR:-$root/../postfire_world_refined}")"
export FIRE_DIGGER_WORLD_DIR="$world"
for file in collision_mesh.usd litter_collision.usd spawn_points.json terrain_height.npy terrain_meta.json world_gt.json; do
    if [[ ! -s "$world/$file" ]]; then
        echo "PostFire 맵 파일 누락: $world/$file (create_postfire_world.py 출력 확인)" >&2
        exit 1
    fi
done
echo "[PostFire] 맵 $world"
cd "$lab"
exec ./isaaclab.sh -p "$@"
