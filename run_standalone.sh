#!/usr/bin/env bash
# PC A의 Smooth_Trees 통합 시뮬레이션을 Isaac Sim 5.1 내장 Python으로 시작한다.
# 시스템 ROS와 분리한 Jazzy·Fast DDS 환경과 Phase 5 보행 모델을 사용한다.
# --check는 앱을 실행하거나 지도를 전송하지 않고 로컬 파일만 확인한다.
set -euo pipefail
base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaacsim}"
# 혼자 시험할 때만 FIRE_DIGGER_DOMAIN_ID 로 바꾼다. 팀 연동 기본값은 116.
export ROS_DOMAIN_ID="${FIRE_DIGGER_DOMAIN_ID:-116}" ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
entry="$base/isaac_sim/run_standalone.py"
for arg in "$@"; do
    case "$arg" in
        --check|--help|-h) exec /usr/bin/python3 -I "$entry" "$@" ;;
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
