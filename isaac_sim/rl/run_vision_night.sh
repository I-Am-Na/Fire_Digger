#!/usr/bin/env bash
# Vision 야간 학습을 한 번만 실행하며 상태 확인과 입력 검사를 분리한다.
# 터미널을 닫아도 계속 실행하고 학습 중에만 절전 전환을 억제한다.
# start 재실행은 같은 폴더의 마지막 저장점에서 재개한다.
# SPOT_NIGHT_PROFILE=v2는 수정한 보상과 복구 정책을 별도 폴더에서 시험한다.
set -euo pipefail
umask 077
rl="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
case "${SPOT_NIGHT_PROFILE:-v1}" in
    v1|v2) job="$HOME/Documents/Fire_Digger_공유/Spot_Vision_Night_${SPOT_NIGHT_PROFILE:-v1}" ;;
    *) echo "SPOT_NIGHT_PROFILE은 v1 또는 v2만 가능해요." >&2; exit 2 ;;
esac
src="$rl/mixed_terrain"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROS_DOMAIN_ID=116
export PYTHONPATH="$rl${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-status}" in
    remote) PYTHONPATH="$HOME/.local/share/spot-night/py" python3 "$src/night_remote.py" ;;
    status) exec python3 "$src/night_status.py" "$job" ;;
    check) CUDA_VISIBLE_DEVICES="" "$lab/_isaac_sim/python.sh" "$src/night.py" check "$job" ;;
    start)
        mkdir -p "$job"
        exec 9>>"$job/job.lock"
        flock -n 9 || { echo "이미 실행 중입니다."; exit 1; }
        if [[ -s "$job/final.json" ]]; then echo "이미 완료된 학습입니다."; exit 0; fi
        bash "$rl/run_vision_night.sh" check
        systemd-inhibit --what=sleep:idle --mode=block --why="Spot Vision" /usr/bin/true
        nohup setsid systemd-inhibit --what=sleep:idle --mode=block --why="Spot Vision" \
            "$lab/_isaac_sim/python.sh" "$src/night.py" run "$job" \
            </dev/null >>"$job/night.log" 2>&1 &
        sleep 3
        exec 9>&-
        if flock -n "$job/job.lock" true; then tail -20 "$job/night.log"; exit 1; fi
        echo "[백그라운드 시작] $job/night.log"
        python3 "$src/night_status.py" "$job" ;;
    *) echo "Usage: bash $0 [check|start|status|remote]" >&2; exit 2 ;;
esac
