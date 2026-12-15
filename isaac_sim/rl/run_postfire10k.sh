#!/usr/bin/env bash
# NVIDIA 지형 Spot Vision 야간 10,000회 실행기. tonight은 한국 시각 22시까지 대기하고 start는 즉시 시작·재개한다.
# check는 CPU 시험만 수행한다. smoke는 별도 폴더에서 Isaac Lab을 실행한다.
# 학습과 검증이 끝날 때까지 절전 전환을 억제하며 결과는 저장소 밖에 남긴다.
set -euo pipefail
umask 077
rl="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
job="$HOME/fire_digger_rl_logs/rsl_rl/spot_vision_rough/nvidia_10000_v1"
export ROS_DOMAIN_ID=116 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$rl:$rl/mixed_terrain${PYTHONPATH:+:$PYTHONPATH}"
export ISAACLAB_PATH="$lab"
mode="${1:-status}"
if (( $# > 1 )); then echo "한 가지 모드만 지정하세요." >&2; exit 2; fi
check_inputs() {
    local usd=("$lab"/_isaac_sim/extscache/omni.usd.libs-*/)
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${usd[0]}bin:${LD_LIBRARY_PATH:-}" \
        PYTHONPATH="${usd[0]}:$PYTHONPATH" "$lab/_isaac_sim/python.sh" "$rl/test_postfire10k.py"
}
case "$mode" in
    check) check_inputs ;;
    status|cancel-wait) exec python3 "$rl/postfire10k.py" "$mode" ;;
    smoke) check_inputs; exec python3 "$rl/postfire10k.py" smoke ;;
    tonight|start)
        if [[ -s "$job/final.json" ]]; then echo "이미 완료된 작업입니다."; exec python3 "$rl/postfire10k.py" status; fi
        mkdir -p "$job"
        flock -n "$job/job.lock" true || { echo "이미 대기 또는 실행 중입니다."; exit 1; }
        check_inputs
        nvidia-smi --query-gpu=name,temperature.gpu,memory.used,memory.total --format=csv
        inhibit=(systemd-inhibit --what=sleep:idle --mode=block --why="Spot Vision 10000")
        "${inhibit[@]}" /usr/bin/true
        nohup setsid "${inhibit[@]}" python3 "$rl/postfire10k.py" "$mode" \
            </dev/null >>"$job/night.log" 2>&1 &
        sleep 3
        if flock -n "$job/job.lock" true; then tail -20 "$job/night.log"; exit 1; fi
        python3 "$rl/postfire10k.py" status
        echo "작업 로그 $job/night.log" ;;
    *) echo "Usage: bash $0 check|smoke|tonight|start|status|cancel-wait" >&2; exit 2 ;;
esac
