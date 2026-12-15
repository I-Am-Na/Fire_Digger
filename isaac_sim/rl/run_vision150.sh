#!/usr/bin/env bash
# 평지 150회 Spot Vision을 NVIDIA 10×20에 적응시키는 실행기다.
# check는 CPU 검사만, smoke는 2회, pilot은 300회, long은 3,000회 학습한다.
# resume은 이 구성의 저장점부터 누적 3,000회까지 새 폴더에서 이어간다.
# 기존 10×20 실행과 잠금을 공유하고 2117은 읽지 않는다.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lab="${ISAACLAB_PATH:-$HOME/IsaacLab}"
logs="$HOME/fire_digger_rl_logs/rsl_rl/spot_vision_rough"
world="$HOME/Documents/Fire_Digger_공유/Spot_Mixed_100_v1/validation_2116"
export ROS_DOMAIN_ID=116 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
mode="${1:-check}"
envs=256
extra=()
case "$mode" in
    check) ;;
    smoke) steps=2; envs=32 ;;
    pilot) steps=300 ;;
    long) steps=3000 ;;
    resume)
        steps=3000
        extra=(--resume "$(realpath -e "${2:?저장 모델 필요}")")
        ;;
    *) echo "Usage: bash $0 check | smoke | pilot | long | resume CHECKPOINT" >&2; exit 2 ;;
esac
if [[ "$mode" != resume && $# -gt 1 ]] || [[ "$mode" == resume && $# -ne 2 ]]; then
    echo "인수 개수를 확인하세요." >&2
    exit 2
fi
cd "$lab"
python="$lab/_isaac_sim/python.sh"
if [[ "$mode" != check ]]; then
    mkdir -p "$logs"
    exec 9>>"$logs/.lock"
    flock -n 9 || { echo "기존 10×20 작업이 진행 중입니다. 종료 후 실행하세요." >&2; exit 1; }
fi
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$python" "$root/test_vision150.py"
if [[ "$mode" != smoke ]]; then
    CUDA_VISIBLE_DEVICES="" "$python" "$root/mixed_terrain/trials.py" check "$world" full --original
fi
if [[ "$mode" == check ]]; then exit 0; fi
run="$(mktemp -d "$logs/$(date +%Y%m%d_%H%M%S)_vision150_${mode}_XXXXXXXX")"
echo "[학습 폴더] $run"
./isaaclab.sh -p "$root/train_vision150.py" --folder "$run" --iterations "$steps" \
    --num_envs "$envs" --seed 42 --headless "${extra[@]}" 2>&1 | tee "$run/train.log"
"$python" - "$run" "$steps" <<'PY'
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
steps = int(sys.argv[2])
s = json.loads((run/"run_status.json").read_text())
if s["phase"] != "completed" or s.get("final") != steps or not (run/f"model_{steps-1}.pt").is_file():
    raise SystemExit("학습 미완료. train.log 확인 필요")
if s["recommended"]:
    print("[추천 모델]", s["recommended"]["model"])
if s["failed_checks"]:
    raise SystemExit(f"학습 완료, 검증 누락 {s['failed_checks']}")
PY
