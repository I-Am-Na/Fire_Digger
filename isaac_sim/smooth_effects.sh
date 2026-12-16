#!/usr/bin/env bash
# 원본, v2(완화 지형), v2-low(단차 추가 완화), v2-low-trees(탄 나무), visual-v2(원본 지형)에서 잔불 8개(낙엽 장면은 매립 2개 포함)의 열원 번짐과 Flow 연기를 준비한다.
# build/check는 앱 없는 USD 처리, sky는 상공 3분할, heat/rgb는 지면 확인용이다.
# litter-arm은 기본으로 첫 매립 잔불 앞에서 시작, litter-spot은 학습 보행을 쓰며 두 모드 모두 맵 예열 후 ROS 2 브리지를 켠다.
# thermal은 기존 ember_vision 소스에 Smooth 전용 설정과 잔불 좌표를 전달한다. litter-demo는 PC A 단독 자동 굴착이다.
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sim="${ISAAC_ROOT:-$HOME/isaacsim}"
world="$here/postfire_world_refined_smooth"
trees=0
unset FIRE_DIGGER_TREE_HEAT_LENGTH_M FIRE_DIGGER_LOCAL_DIG
if [[ "${1:-}" == v2-low-trees ]]; then
    trees=1
    # 공유 YAML은 보존하고 나무 장면의 뷰어와 ROS 열화상에 같은 감쇠 길이를 쓴다.
    export FIRE_DIGGER_TREE_HEAT_LENGTH_M=0.8
    echo "[Smooth] v2-low-trees · 열 확산 감쇠 길이 ${FIRE_DIGGER_TREE_HEAT_LENGTH_M} m"
    shift
    if [[ "${1:-}" == litter-demo ]]; then
        case "${2:-buried}" in
            buried|buried2) ;;
            *) echo "단독 굴착 대상은 buried 또는 buried2입니다." >&2; exit 2 ;;
        esac
        export FIRE_DIGGER_LOCAL_DIG=1
        set -- litter-arm "${2:-buried}"
    fi
    case "${1:-litter-spot}" in
        litter|litter-spot|litter-arm|litter-thermal|litter-yolo|build|check|litter-build|litter-check) ;;
        *) echo "v2-low-trees는 낙엽 장면 전용입니다." >&2; exit 2 ;;
    esac
    # 지형, 조명, 매립 정답과 열화상 설정은 v2-low를 공유한다.
    set -- v2-low "$@"
fi
export FIRE_DIGGER_SMOOTH_VERSION=v1
case "${1:-}" in
    v2|v2-low|visual-v2)
        export FIRE_DIGGER_SMOOTH_VERSION="$1"
        shift
        if [[ $# == 0 ]]; then set -- litter-spot 1; fi
        if [[ "$FIRE_DIGGER_SMOOTH_VERSION" != visual-v2 ]]; then
            world="${world}_${FIRE_DIGGER_SMOOTH_VERSION//-/_}"
        else
            case "$1" in
                litter|litter-arm|litter-spot|litter-thermal|litter-yolo|check|build) ;;
                *) echo "visual-v2는 낙엽 장면 전용입니다." >&2; exit 2 ;;
            esac
        fi
        echo "[Smooth] $FIRE_DIGGER_SMOOTH_VERSION · 지형 $world"
        ;;
esac
effects="$world/effects_capture"
vision="$here/../ros2_ws/src/ember_vision"
export ROS_DOMAIN_ID=116 PYTHONDONTWRITEBYTECODE=1
case "${1:-check}" in
    build|check|litter-build|litter-check)
        generator=create_smooth_effects.py
        if [[ "${1:-check}" == litter-* ]]; then generator=create_litter_effects.py; fi
        if [[ "$FIRE_DIGGER_SMOOTH_VERSION" == visual-v2 ]]; then
            generator=create_visual_v2.py
        fi
        if (( trees )); then
            generator=create_smooth_trees.py
        fi
        usd=("$sim"/extscache/omni.usd.libs-*/)
        timeline=("$sim"/extscache/omni.timeline-[0-9]*/)
        args=()
        if [[ "${1:-check}" == *check ]]; then args+=(--check); fi
        CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${usd[0]}bin:${LD_LIBRARY_PATH:-}" \
            PYTHONPATH="${usd[0]}:${timeline[0]}:$vision:${PYTHONPATH:-}" \
            exec "$sim/python.sh" "$here/$generator" "${args[@]}" ;;
    heat|rgb|sky|litter|litter-spot|litter-arm)
        unset FIRE_DIGGER_SPOT_PILE FIRE_DIGGER_DRIVE
        bridge_args=()
        if [[ "$1" == litter-spot || "$1" == litter-arm ]]; then
            # Kit 시작 직후 __enable_ros_bridge에서 발생한 네이티브 충돌을 피한다.
            bridge_args=(--/isaac/startup/ros_bridge_extension=)
            export FIRE_DIGGER_DRIVE="$1"
            export FIRE_DIGGER_RUNTIME="$here/runtime"
            if [[ "$1" == litter-arm ]]; then
                export FIRE_DIGGER_SPOT_PILE="${2:-buried}"
                case "$FIRE_DIGGER_SPOT_PILE" in
                    buried|buried2|easy|1|2) ;;
                    *) echo "시작 위치는 buried, buried2, easy, 1 또는 2" >&2; exit 2 ;;
                esac
            else
                export FIRE_DIGGER_SPOT_PILE="${2:-1}"
                [[ "$FIRE_DIGGER_SPOT_PILE" =~ ^[12]$ ]] || { echo "낙엽 번호는 1 또는 2" >&2; exit 2; }
            fi
            assets=(.assets/spot_stowed.usda checkpoints/curriculum_phase5_actor_235.pt)
            if [[ "$1" == litter-arm ]]; then
                assets=(.assets/spot_with_arm.usd)
                [[ -s "$world/terrain_height.npy" && -s "$world/terrain_meta.json" ]] || { echo "Smooth 높이맵 누락" >&2; exit 1; }
            fi
            for asset in "${assets[@]}"; do
                [[ -s "$here/rl/$asset" ]] || { echo "필수 파일 없음: rl/$asset" >&2; exit 1; }
            done
        fi
        if [[ "$1" == litter* ]]; then
            effects="$world/effects_litter"
            version_args=()
            if [[ "$FIRE_DIGGER_SMOOTH_VERSION" == v2* ]]; then version_args=("$FIRE_DIGGER_SMOOTH_VERSION"); fi
            if [[ ! -s "$world/effects_capture/Smooth_Embers.usda" && "$FIRE_DIGGER_SMOOTH_VERSION" == v2* ]]; then
                bash "$here/smooth_effects.sh" "${version_args[@]}" build
            fi
            [[ -s "$effects/embers_gt.json" ]] || bash "$here/smooth_effects.sh" "${version_args[@]}" litter-build
        fi
        export FIRE_DIGGER_CAPTURE="$vision/tools/capture_smoke_dataset.py"
        export FIRE_DIGGER_EFFECT_SCENE="$effects/Smooth_Embers.usda"
        if [[ "$FIRE_DIGGER_SMOOTH_VERSION" == visual-v2 ]]; then
            export FIRE_DIGGER_EFFECT_SCENE="$here/postfire_world_visual_v2/Smooth_Visual_V2.usdc"
            [[ -s "$FIRE_DIGGER_EFFECT_SCENE" ]] || bash "$here/smooth_effects.sh" visual-v2 build
        fi
        if (( trees )); then
            export FIRE_DIGGER_EFFECT_SCENE="$effects/Smooth_Trees.usda"
            if [[ ! -s "$FIRE_DIGGER_EFFECT_SCENE" || ! -s "$effects/trees_gt.json" ]]; then
                bash "$here/smooth_effects.sh" v2-low-trees build
            fi
            echo "[Smooth] 탄 나무 8그루 · $FIRE_DIGGER_EFFECT_SCENE"
        fi
        unset FIRE_DIGGER_HEAT_MAP FIRE_DIGGER_SKY_VIEW
        if [[ "$1" == sky || "$1" == litter ]]; then export FIRE_DIGGER_SKY_VIEW="$here/runtime/sky_view.py"; fi
        if [[ "$1" == heat ]]; then export FIRE_DIGGER_HEAT_MAP="$effects/Smooth_Heat.png"; fi
        [[ -f "$FIRE_DIGGER_EFFECT_SCENE" ]] || { echo "먼저 bash $0 build 실행" >&2; exit 1; }
        exec bash "$here/launch_isaac.sh" "${bridge_args[@]}" --enable omni.flowusd --/rtx/flow/enabled=true \
            --exec "$here/runtime/open_smooth_effects.py" ;;
    thermal|litter-thermal|litter-yolo)
        gt="$world/embers_gt.json"
        if [[ "$1" == litter-* ]]; then
            effects="$world/effects_litter"
            gt="$effects/embers_gt.json"
        fi
        source /opt/ros/jazzy/setup.bash
        export PYTHONPATH="$vision:${PYTHONPATH:-}" RMW_IMPLEMENTATION=rmw_fastrtps_cpp
        [[ -s "$gt" && -s "$effects/vision_smooth.yaml" ]] || exit 1
        params=(--ros-args --params-file "$effects/vision_smooth.yaml" -p use_sim_time:=true)
        thermal=(python3 -m ember_vision.thermal_sim_node "${params[@]}" -p "ground_truth_file:=$gt")
        if (( trees )); then
            thermal+=(-p "heat_spread.length_m:=$FIRE_DIGGER_TREE_HEAT_LENGTH_M")
        fi
        if [[ "$1" != litter-yolo ]]; then exec "${thermal[@]}"; fi

        py="${YOLO_PYTHON:-$HOME/.venvs/fire-digger-yolo/bin/python}"
        model="${YOLO_MODEL:-$vision/model.pt}"
        if [[ -z "${YOLO_MODEL:-}" && ! -s "$model" ]]; then model="$vision/best.pt"; fi
        [[ -s "$model" && -x "$py" ]] || { echo "YOLO_MODEL 또는 YOLO_PYTHON 확인: $model / $py" >&2; exit 1; }
        export YOLO_AUTOINSTALL=False
        echo "Spot RGB 연기 탐지 $model · 매립 열화상 $gt · 화면 /hotspot/debug_image"
        children=()
        stop_vision() {
            for pid in "${children[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
            wait || true
        }
        trap stop_vision EXIT
        trap 'exit 130' INT TERM
        "${thermal[@]}" &
        children+=("$!")
        "$py" -m ember_vision.hotspot_detector_node "${params[@]}" \
            -p algorithm:=yolo -p "yolo_model:=$model" -p yolo_device:=cpu -p target_frame:=odom &
        children+=("$!")
        wait -n "${children[@]}" ;;
    *) echo "사용법: bash $0 [v2|v2-low|v2-low-trees|visual-v2] build|check|sky|heat|rgb|thermal|litter-build|litter-check|litter|litter-spot [1|2]|litter-arm [buried|buried2|easy|1|2]|litter-thermal|litter-yolo" >&2; exit 2 ;;
esac
