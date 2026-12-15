#!/usr/bin/env bash
# Blind Rough 150회 체크포인트부터 6단계 3,000회 훈련을 순서대로 실행한다.
# 단계마다 훈련·험지 평가·평지 평가를 분리하고 선택된 모델을 다음 단계에 넘긴다.
# check는 앱 없이 입력을 검사하며 train 재실행 시 완료 단계와 저장된 회차를 활용한다.
# monitor는 학습 잠금과 별도로 같은 작업 폴더를 읽는다.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
job="${SPOT_CURRICULUM_DIR:-$HOME/Documents/Fire_Digger_공유/Blind_Rough_3000_m9yxi145}"
script="$root/spot_curriculum.py"
mode="${1:-check}"
if [[ "$mode" == monitor ]]; then
    exec "$lab/_isaac_sim/python.sh" "$root/spot_curriculum_monitor.py" "$job" --port "${2:-8767}"
fi
last="${2:-6}"
[[ "$mode" == check || "$mode" == train ]] && [[ "$last" =~ ^[1-6]$ ]] || {
    echo "Usage: bash $0 [check|train [1-6]|monitor [PORT]]" >&2
    exit 2
}
mkdir -p "$job"
job="$(realpath "$job")"
exec 9>"$job/.lock"
flock -n 9 || { echo "이미 실행 중인 작업 폴더입니다." >&2; exit 1; }
echo "[작업 폴더] $job"
"$lab/_isaac_sim/python.sh" "$script" check "$job"
if [[ "$mode" == check ]]; then exit 0; fi
cd "$lab"
for ((stage=1; stage<=last; stage++)); do
    dir="$job/stage_$stage"
    if [[ -s "$dir/selected.json" ]]; then continue; fi
    for phase in train rough flat; do
        if [[ -s "$dir/$phase.json" ]]; then continue; fi
        echo "[진행] $stage 단계 $phase"
        ./isaaclab.sh -p "$script" "$phase" "$job" --stage "$stage" --headless 2>&1 | tee -a "$dir/$phase.log"
        [[ -s "$dir/$phase.json" ]] || { echo "실행 미완료: $dir/$phase.log" >&2; exit 1; }
    done
    "$lab/_isaac_sim/python.sh" "$script" select "$job" --stage "$stage"
done
echo "[선택 결과] $job/stage_$last/selected.json"
cat "$job/stage_$last/selected.json"
echo
