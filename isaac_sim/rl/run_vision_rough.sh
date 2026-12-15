#!/usr/bin/env bash
# 공개 Vision을 장착형 Spot과 NVIDIA 10×20 험지에서 학습한다.
# check는 CPU만 사용하고 smoke는 짧은 학습, train은 학습 후 2116 검증을 수행한다.
# validate는 저장 모델을 100건, full은 800건 평가하며 2117을 사용하지 않는다.
# long은 첫 3,000회, extend는 해당 저장본에서 64대로 4,000회를 더 학습한다.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
python="$lab/_isaac_sim/python.sh"
logs="$HOME/fire_digger_rl_logs/rsl_rl/spot_vision_rough"
world="$HOME/Documents/Fire_Digger_공유/Spot_Mixed_100_v1/validation_2116"
export ROS_DOMAIN_ID=116 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
mode="${1:-check}"
case "$mode" in
    check|smoke|train) ;;
    extend|extend-check)
        [[ $# == 1 ]] || { echo "사용법: bash $0 $mode" >&2; exit 2; }
        ;;
    long)
        [[ $# == 1 ]] || { echo "사용법: bash $0 long" >&2; exit 2; }
        mode=train
        set -- train 3000 256 2e-5
        ;;
    validate|full) model="$(realpath -e "${2:?모델 경로 필요}")" ;;
    *) echo "Usage: bash $0 check | smoke | long | extend-check | extend | train [iterations] [envs] [lr] | validate MODEL | full MODEL" >&2; exit 2 ;;
esac
cd "$lab"
if [[ "$mode" == extend || "$mode" == extend-check ]]; then
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$python" "$root/train_vision_rough.py" --check --extend
    CUDA_VISIBLE_DEVICES="" "$python" "$root/mixed_terrain/trials.py" check "$world" full --original
    if [[ "$mode" == extend-check ]]; then exit 0; fi
fi
if [[ "$mode" == check ]]; then
    CUDA_VISIBLE_DEVICES="" "$python" "$root/train_vision_rough.py" --check
    CUDA_VISIBLE_DEVICES="" "$python" "$root/test_vision_rough.py"
    CUDA_VISIBLE_DEVICES="" "$python" "$root/mixed_terrain/trials.py" check "$world" full --original
    exit 0
fi
mkdir -p "$logs"
exec 9>>"$logs/.lock"
flock -n 9 || { echo "10×20 작업이 실행 중입니다." >&2; exit 1; }
if [[ "$mode" == extend ]]; then
    run="$(mktemp -d "$logs/$(date +%Y%m%d_%H%M%S)_extend_XXXXXXXX")"
    echo "[학습 폴더] $run"
    echo "[추가 학습] 64대 · 누적 3,001~7,000회 · 100회마다 저장 · 학습 종료 후 2116 검증"
    ./isaaclab.sh -p "$root/train_vision_rough.py" --folder "$run" --extend --headless 2>&1 | tee "$run/train.log"
    model="$run/model_6999.pt"
    [[ -s "$model" ]] && grep -Fq '[학습 완료]' "$run/train.log" || { echo "추가 학습 미완료" >&2; exit 1; }
elif [[ "$mode" == train || "$mode" == smoke ]]; then
    steps="${2:-200}"
    envs="${3:-64}"
    lr="${4:-2e-5}"
    if [[ "$mode" == smoke ]]; then steps=2; envs=20; fi
    [[ "$steps" =~ ^[1-9][0-9]*$ && "$envs" =~ ^[1-9][0-9]*$ ]] || exit 2
    if [[ "$steps" == 3000 ]]; then
        CUDA_VISIBLE_DEVICES="" "$python" "$root/mixed_terrain/trials.py" check "$world" full --original
        echo "[장기 학습] ${envs}대 · 3,000회 · 100회마다 저장 · 500회마다 2116 검증 · 자동 복구 없음"
    fi
    run="$(mktemp -d "$logs/$(date +%Y%m%d_%H%M%S)_${mode}_XXXXXXXX")"
    echo "[학습 폴더] $run"
    ./isaaclab.sh -p "$root/train_vision_rough.py" --folder "$run" --iterations "$steps" \
        --num_envs "$envs" --lr "$lr" --headless 2>&1 | tee "$run/train.log"
    model="$run/model_$((steps-1)).pt"
    [[ -s "$model" ]] && grep -Fq '[학습 완료]' "$run/train.log" || { echo "학습 미완료" >&2; exit 1; }
    if [[ "$mode" == smoke ]]; then exit 0; fi
    if [[ "$steps" == 3000 ]]; then
        echo "[검증 결과] $run/validation_2116.jsonl"
        if grep -Fq '[검증 누락]' "$run/train.log"; then exit 1; fi
        exit 0
    fi
fi
phase=validate
if [[ "$mode" == full ]]; then phase=holdout; fi
out="$(mktemp -d "$logs/$(date +%Y%m%d_%H%M%S)_2116_${phase}_XXXXXXXX")"
echo "[2116 검증 폴더] $out"
echo "$model" > "$out/model.txt"
./isaaclab.sh -p "$root/mixed_terrain/night_worker.py" "$phase" "$out" "$model" "$world" 0 \
    --headless 2>&1 | tee "$out/eval.log"
"$python" - "$out/$phase.json" "$phase" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    rows = json.load(stream)
n = len(rows)
if n != (100 if sys.argv[2] == "validate" else 800):
    raise SystemExit("평가 건수 오류")
k = sum(row["completed"] for row in rows)
z = 1.96
p = k/n
mid = (p + z*z/(2*n))/(1 + z*z/n)
half = z*(p*(1-p)/n + z*z/(4*n*n))**.5/(1+z*z/n)
print(f"[2116] 완주 {k}/{n} ({p:.2%}) Wilson 95% {mid-half:.2%} ~ {mid+half:.2%}")
PY
