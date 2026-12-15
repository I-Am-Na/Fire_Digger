#!/usr/bin/env bash
# 10×20에서 3,000회 학습한 Spot Vision을 refined_smooth에서 시험한다.
# check는 CPU 확인, play는 한 대의 GUI 재생, eval은 화면 없는 전체 평가다.
# spawn-eval은 과거 합본 메시 시험과 스폰 자세만 다르게 하고 spawn-play는 전체 장면에서 보여준다.
# v2-play와 v2-eval은 통나무·그루터기가 없는 보행 전용 장면을 사용한다.
set -euo pipefail
rl="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
root="$HOME/fire_digger_rl_logs/rsl_rl/spot_vision_rough"
export ROS_DOMAIN_ID=116 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$rl:$rl/mixed_terrain${PYTHONPATH:+:$PYTHONPATH}"
export FIRE_DIGGER_WORLD_DIR="$(realpath -e "$rl/../postfire_world_refined_smooth")"
mode="${1:-check}"
if (( $# )); then shift; fi
extra=()
tag=smooth3000
case "$mode" in
    v2-check|v2-play|v2-eval)
        export FIRE_DIGGER_WORLD_DIR="$(realpath -e "$rl/../postfire_world_refined_smooth_v2/walk")"
        extra=(--walk-v2); mode="${mode#v2-}"; tag=smooth_v2_walk ;;
    spawn-check|spawn-eval) extra=(--spawn-test mesh); mode="${mode#spawn-}"; tag=smooth3000_spawn ;;
    spawn-play) extra=(--spawn-test scene); mode=play ;;
esac
case "$mode" in
    check|play|eval|wait-play|wait-eval) ;;
    *) echo "Usage: bash $0 check|play [CASE ...]|eval|wait-play|wait-eval|spawn-check|spawn-play|spawn-eval|v2-check|v2-play|v2-eval" >&2; exit 2 ;;
esac
if [[ "$mode" != *play && $# -ne 0 ]]; then echo "시험 ID는 play에서만 지정하세요." >&2; exit 2; fi
for id in "$@"; do
    [[ "$id" =~ ^(yaw_[0-9]{3}|obstacles)_[0-9]{3}$ ]] || { echo "잘못된 시험 ID $id" >&2; exit 2; }
done
cd "$lab"
usd=("$lab"/_isaac_sim/extscache/omni.usd.libs-*/)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 LD_LIBRARY_PATH="${usd[0]}bin:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH="${usd[0]}:$PYTHONPATH" "$lab/_isaac_sim/python.sh" "$rl/vision_smooth.py" check "$@" "${extra[@]}"
if [[ "$mode" == check ]]; then exit 0; fi
exec 9>>"$root/.lock"
if [[ "$mode" == wait-* ]]; then
    echo "[대기] 기존 10×20 작업 종료 후 실행합니다."
    flock 9
else
    flock -n 9 || { echo "다른 작업 진행 중. 종료 후 같은 명령으로 다시 실행하세요." >&2; exit 1; }
fi
if [[ "$mode" == *play ]]; then
    exec ./isaaclab.sh -p "$rl/vision_smooth.py" play "$@" "${extra[@]}"
fi
out="$(mktemp -d "$root/$(date +%Y%m%d_%H%M%S)_${tag}_XXXXXXXX")"
echo "[결과 폴더] $out"
./isaaclab.sh -p "$rl/vision_smooth.py" eval "${extra[@]}" --output "$out" --headless 2>&1 | tee "$out/eval.log"
test -s "$out/summary.json"
if [[ "$tag" == smooth3000_spawn ]]; then test -s "$out/spawn_comparison.json"; fi
