#!/usr/bin/env bash
# 공개 Spot Vision 가중치를 검증하고 팔·갈퀴 장착 평지에서 하중 지지 보상으로 학습한다.
# train200은 200회 학습 후 관절 초기값을 고정한 100개 환경에서 다섯 정책을 평가한다.
# compare 모드는 기존 Vision 실행 폴더를 받아 영상과 CSV만 새 폴더에 저장한다.
# rough150은 학습 없이 150회 모델을 PostFire에서 Blind와 같은 200건으로 평가한다.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
python="$lab/_isaac_sim/python.sh"
results="$HOME/Documents/Fire_Digger_공유/Spot_Vision_평지"
models="$results/v4.0.0"
robot="$root/.assets/spot_stowed_rake_lower.usda"
mode="${1:-check}"
case "$mode" in
    check|train200|rough150|compare) ;;
    *) echo "Usage: $0 [check|train200|rough150|compare RUN]" >&2; exit 2 ;;
esac
[[ -s "$robot" ]] || { echo "모델 누락: $robot" >&2; exit 1; }
train=("$root/train_blind_rough_flat.py" --vision --load-support --robot "$robot" --policy "$models/spot_vision.pt")
if [[ "$mode" == rough150 ]]; then
    shared="$HOME/Documents/Fire_Digger_공유"
    read -r run < "$results/20261214_173928_FFWV4cBv/run.txt"
    [[ -s "$run/model_149.pt" ]] || { echo "모델 누락: $run/model_149.pt" >&2; exit 1; }
    results="$shared/Spot_Vision_험지비교"
    mkdir -p "$results"
    output="$(mktemp -d "$results/$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
    echo "[Vision 험지 평가 폴더] $output"
    cd "$lab"
    ./isaaclab.sh -p "$root/compare_blind_rough_flat.py" --robot "$robot" --run "$run" \
        --postfire "$shared/Spot_STEP2/postfire_world_refined" \
        --blind-baseline "$shared/Blind_Rough_험지비교/20261214_172319_CoMX9XjV" \
        --output "$output" --num_envs 100 --seed 116 --headless --enable_cameras 2>&1 | tee "$output/compare.log"
    grep -Fq '[험지 평가 완료]' "$output/compare.log"
    echo "[비교 저장 완료] $output/blind_vs_vision.csv"
    exit 0
fi
if [[ "$mode" != compare ]]; then
    "$python" "$root/spot_vision_flat.py" "$models"
    "$python" "${train[@]}" --check
    if [[ "$mode" == check ]]; then exit 0; fi
fi
mkdir -p "$results"
output="$(mktemp -d "$results/$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
echo "[Vision 영상·평가 폴더] $output"
cd "$lab"
if [[ "$mode" == train200 ]]; then
    ./isaaclab.sh -p "${train[@]}" --iterations 200 --num_envs 64 --seed 42 --headless \
        --run-file "$output/run.txt" 2>&1 | tee "$output/train.log"
    read -r run < "$output/run.txt"
else
    run="${2:?완료된 Vision 학습 폴더의 절대 경로 필요}"
fi
"$python" -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s.get("vision") and s.get("final")==200 and s.get("load_support") else 1)' "$run/run_status.json"
./isaaclab.sh -p "$root/compare_blind_rough_flat.py" --robot "$robot" --run "$run" \
    --output "$output" --num_envs 100 --seed 116 --headless --enable_cameras 2>&1 | tee "$output/compare.log"
grep -Fq '[평지 비교 완료]' "$output/compare.log"
echo "[Vision 저장 완료] $output"
