#!/usr/bin/env bash
# 장착 Spot의 Blind Rough·Vision 150회 모델을 같은 혼합 검증 맵에서 비교한다.
# original은 2116에서 공개 Vision 원본만 평가하고 original-check는 CPU 검사만 한다.
# check는 CPU 입력 검사만 하고 pilot과 full은 앱을 모델별로 한 번씩 순차 실행한다.
# 결과와 로그를 새 폴더에 보관하며 원본 가중치와 학습 경로에는 쓰지 않는다.
set -euo pipefail
rl="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
shared="$HOME/Documents/Fire_Digger_공유"
src="$rl/mixed_terrain"
mode="${1:-check}"
seed="${2:-2116}"
policies=(blind vision)
options=()
if [[ "$mode" == original || "$mode" == original-check ]]; then
    [[ $# == 1 ]] || { echo "공개 원본은 2116 전용입니다." >&2; exit 2; }
    policies=(original)
    options=(--original)
    if [[ "$mode" == original-check ]]; then mode=check; else mode=full; fi
elif [[ $# -gt 2 || ! "$mode" =~ ^(check|pilot|full)$ || ! "$seed" =~ ^(2116|2117)$ ]]; then
    echo "Usage: bash $0 [check|pilot|full] [2116|2117] | original-check | original" >&2
    exit 2
fi
world="$shared/Spot_Mixed_100_v1/validation_$seed"
export PYTHONPATH="$rl${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 ROS_DOMAIN_ID=116
check_cpu() {
    CUDA_VISIBLE_DEVICES="" "$lab/_isaac_sim/python.sh" "$src/trials.py" "$@" "${options[@]}"
}
if [[ "$mode" == check ]]; then
    check_cpu check "$world" full
    exit 0
fi
base="$shared/Spot_Mixed_150"
mkdir -p "$base"
exec 9>"$base/.lock"
flock -n 9 || { echo "혼합 지형 비교가 이미 실행 중입니다." >&2; exit 1; }
job="$(mktemp -d "$base/$(date +%Y%m%d_%H%M%S)_${1}_${seed}_XXXXXXXX")"
echo "[결과 폴더] $job"
check_cpu prepare "$world" "$mode" "$job"
cd "$lab"
for policy in "${policies[@]}"; do
    ./isaaclab.sh -p "$src/evaluate.py" "$policy" "$job" --headless 2>&1 | tee "$job/$policy.log"
    [[ -s "$job/$policy.json" ]] || { echo "실행 미완료. 로그 $job/$policy.log" >&2; exit 1; }
done
check_cpu report "$world" "$mode" "$job"
