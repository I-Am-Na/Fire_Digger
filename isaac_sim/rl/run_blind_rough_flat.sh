#!/usr/bin/env bash
# prepare_spot.py --blind-flat으로 만든 손목 아래 갈퀴 모델을 학습과 비교에 함께 쓴다.
# train200은 공개 원본에서 200회 학습하고 원본과 50회 간격 모델을 비교한다.
# support200은 train200과 같은 조건에서 몸체 높이와 기울기 보상만 추가한다.
# fixed150과 rough150은 관절 초기값을 고정하고 하중 지지 150회 모델을 평지와 험지에서 평가한다.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
policy="$HOME/spot_blind_rough_eval.Zlf0MViW/spot_blind_rough.pt"
robot="$root/.assets/spot_stowed_rake_lower.usda"
if [[ ! -s "$robot" || "$root/prepare_spot.py" -nt "$robot" ]]; then
    echo "갈퀴 모델 재생성 필요 (numpy, usd-core 설치 환경): python3 $root/prepare_spot.py --blind-flat" >&2
    exit 1
fi
echo "[평지 로봇] $robot"
args=("$root/train_blind_rough_flat.py" --policy "$policy" --robot "$robot")
case "${1:-check}" in
    check) exec "$lab/_isaac_sim/python.sh" "${args[@]}" --check ;;
    train)
        shift
        cd "$lab"
        exec ./isaaclab.sh -p "${args[@]}" --headless "$@"
        ;;
    compare|train200|support200|fixed150|rough150|compare200)
        extra=()
        count=16
        run="$HOME/fire_digger_rl_logs/rsl_rl/spot_postfire/2026-12-14_16-33-12_blind_rough_flat_7iassu8e"
        results="$HOME/Documents/Fire_Digger_공유/Blind_Rough_평지비교"
        marker='[평지 비교 완료]'
        baseline="$results/20261214_170604_7Af96aQO"
        if [[ "$1" == rough150 ]]; then
            results="$HOME/Documents/Fire_Digger_공유/Blind_Rough_험지비교"
            marker='[험지 평가 완료]'
        fi
        mkdir -p "$results"
        output="$(mktemp -d "$results/$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
        echo "[영상·평가 폴더] $output"
        cd "$lab"
        if [[ "$1" == train200 || "$1" == support200 ]]; then
            if [[ "$1" == support200 ]]; then args+=(--load-support); fi
            count=100
            ./isaaclab.sh -p "${args[@]}" --iterations 200 --num_envs 64 --seed 42 \
                --run-file "$output/run.txt" --headless 2>&1 | tee "$output/train.log"
            read -r run < "$output/run.txt"
        elif [[ "$1" == fixed150 ]]; then
            count=100
            read -r run < "$baseline/run.txt"
            extra=(--fixed150-baseline "$baseline")
        elif [[ "$1" == rough150 ]]; then
            count=100
            read -r run < "$baseline/run.txt"
            extra=(--postfire "$HOME/Documents/Fire_Digger_공유/Spot_STEP2/postfire_world_refined")
        elif [[ "$1" == compare200 ]]; then
            count=100
            run="${2:?완료된 200회 학습 폴더의 절대 경로 필요}"
        fi
        if [[ "$1" == fixed150 || "$1" == rough150 ]]; then
            [[ -s "$run/model_149.pt" ]] || { echo "모델 누락: $run/model_149.pt" >&2; exit 1; }
        elif [[ "$count" == 100 ]]; then
            for index in 49 99 149 199; do
                [[ -s "$run/model_$index.pt" ]] || { echo "모델 누락: $run/model_$index.pt" >&2; exit 1; }
            done
        fi
        ./isaaclab.sh -p "$root/compare_blind_rough_flat.py" --robot "$robot" --run "$run" \
            --output "$output" --num_envs "$count" --seed 116 "${extra[@]}" --headless --enable_cameras 2>&1 | tee "$output/compare.log"
        grep -Fq "$marker" "$output/compare.log" || exit 1
        echo "[저장 완료] $output"
        ;;
    *) echo "Usage: $0 [check|train|compare|train200|support200|fixed150|rough150|compare200 RUN]" >&2; exit 2 ;;
esac
