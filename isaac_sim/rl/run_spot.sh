#!/usr/bin/env bash
# PostFire Spot 학습, 자동 평가, 재생과 체크포인트 영상 저장을 지원한다.
# prepare_spot.py로 만든 고정 팔 모델과 train_postfire.py, play_postfire.py를 사용한다.
# monitor는 macOS·Linux의 Python에서 Isaac Lab과 MuJoCo 결과를 읽는다.
# 기본 맵은 postfire_world_refined이고 FIRE_DIGGER_WORLD_DIR로 다른 맵 폴더를 선택할 수 있다.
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
    *) echo "Usage: $0 [smoke|train|evaluate|video|play|tensorboard|monitor] [options]" >&2; exit 2 ;;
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
