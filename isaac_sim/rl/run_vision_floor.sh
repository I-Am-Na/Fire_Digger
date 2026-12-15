#!/usr/bin/env bash
# Spot Vision 평지 150회 모델을 원본과 평활화 맵에서 따로 재생한다.
# check는 앱 없이 입력만 확인하며 run은 영상과 비교 보고서를 새 경로에 남긴다.
# 학습과 체크포인트 수정 없이 두 프로세스가 같은 plan.json을 읽는다.
set -euo pipefail
rl="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
python="$lab/_isaac_sim/python.sh"
export ROS_DOMAIN_ID=116 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$rl${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-check}" in
    check) exec "$python" "$rl/vision_floor_plan.py" ;;
    run) ;;
    report) exec "$python" "$rl/vision_floor_report.py" "${2:?결과 폴더가 필요합니다}" ;;
    *) echo "Usage: bash $0 [check|run|report RESULT_DIR]" >&2; exit 2 ;;
esac
root="$HOME/Documents/Fire_Digger_공유/Spot_Vision_바닥비교"
mkdir -p "$root"
output="$(mktemp -d "$root/$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
echo "[평가 폴더] $output"
"$python" "$rl/vision_floor_plan.py" --output "$output"
cd "$lab"
for floor in refined smooth; do
    ./isaaclab.sh -p "$rl/vision_floor_worker.py" --results "$output" --floor "$floor" \
        --headless --enable_cameras 2>&1 | tee "$output/$floor.log"
    grep -Fq "[평가 완료] $floor" "$output/$floor.log"
done
"$python" "$rl/vision_floor_report.py" "$output"
