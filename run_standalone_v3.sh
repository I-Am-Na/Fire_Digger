#!/usr/bin/env bash
# PC A 3차 실행기로 Phase 5 보행과 굴착·소화 브리지를 함께 시작한다.
# ROS 2 Jazzy와 Fast DDS를 사용하며 팀 연동 도메인은 116이다.
# --check는 설치된 Kit Python과 OpenUSD만으로 맵과 소화 키트를 검사한다.
set -euo pipefail
base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaacsim}"
# 혼자 시험할 때만 FIRE_DIGGER_DOMAIN_ID 로 바꾼다. 팀 연동 기본값은 116.
export ROS_DOMAIN_ID="${FIRE_DIGGER_DOMAIN_ID:-116}" ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
entry="$base/isaac_sim/run_standalone_v3.py"
for arg in "$@"; do
    case "$arg" in
        --check)
            usd=("$ISAAC_ROOT"/extscache/omni.usd.libs-*)
            bundle=("$ISAAC_ROOT"/extscache/omni.kit.pip_archive-*/pip_prebundle)
            unset PYTHONHOME LD_PRELOAD
            export LD_LIBRARY_PATH="${usd[0]}/bin:${usd[0]}/bin/deps:$ISAAC_ROOT/kit"
            export PYTHONPATH="${bundle[0]}:${usd[0]}:$ISAAC_ROOT/exts/omni.isaac.core_archive/pip_prebundle:$ISAAC_ROOT/exts/omni.pip.compute/pip_prebundle"
            exec "$ISAAC_ROOT/kit/python/bin/python3" -B -s "$entry" "$@"
            ;;
        --help|-h) exec /usr/bin/python3 -I "$entry" "$@" ;;
    esac
done

# Kit Python 3.11에 시스템 ROS Python 3.12와 다른 작업공간의 라이브러리가 섞이지 않게 한다.
unset PYTHONHOME AMENT_PREFIX_PATH COLCON_PREFIX_PATH
export CARB_APP_PATH="$ISAAC_ROOT/kit" ISAAC_PATH="$ISAAC_ROOT" EXP_PATH="$ISAAC_ROOT/apps"
export PYTHONPATH="$ISAAC_ROOT/exts/isaacsim.ros2.bridge/jazzy/rclpy"
export LD_LIBRARY_PATH="$ISAAC_ROOT/exts/isaacsim.ros2.bridge/jazzy/lib"
bundle="$ISAAC_ROOT/exts/omni.isaac.ml_archive/pip_prebundle"
for dir in "$bundle"/nvidia/*/lib "$bundle/cusparselt/lib"; do
    if [[ -d "$dir" ]]; then LD_LIBRARY_PATH="$dir:$LD_LIBRARY_PATH"; fi
done
source "$ISAAC_ROOT/setup_python_env.sh"
# python.sh는 LD_PRELOAD를 덮어쓰므로 Kit과 기존 PC A의 cuDNN을 함께 지정한다.
export LD_PRELOAD="$CARB_APP_PATH/libcarb.so"
cudnn="$bundle/nvidia/cudnn/lib/libcudnn.so.9"
if [[ -r "$cudnn" ]]; then LD_PRELOAD="$LD_PRELOAD:$cudnn"; fi
exec "$CARB_APP_PATH/python/bin/python3" -u "$entry" "$@"
