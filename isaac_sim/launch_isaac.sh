#!/usr/bin/env bash
# PC A Isaac Sim 실행 시 내장 CUDA와 ROS 2 Jazzy 라이브러리 경로를 설정한다.
# isaac_fix와 같은 CUDA 검색 경로와 cuDNN 우선 로드를 이 프로세스에만 적용한다.
# 시스템 /opt/ros 및 사용자 셸 설정은 변경하지 않는다.
# 연동: ROS_DOMAIN_ID=116 (팀 결정, PC B 동일), RMW rmw_fastrtps_cpp (INTERFACE_SPEC 0.1).
set -euo pipefail

ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaacsim}"

# ros_set의 Python 3.12 패키지가 Kit의 Python 3.11용 rclpy를 가리지 않게 한다.
unset PYTHONPATH PYTHONHOME
IFS=: read -r -a ros_prefixes <<< "/opt/ros/jazzy:${AMENT_PREFIX_PATH:-}:${COLCON_PREFIX_PATH:-}"
IFS=: read -r -a inherited_libs <<< "${LD_LIBRARY_PATH:-}"
unset LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH
for dir in "${inherited_libs[@]}"; do
    [[ -n "$dir" ]] || continue
    for prefix in "${ros_prefixes[@]}"; do
        if [[ -n "$prefix" && "$dir" == "$prefix"/* ]]; then continue 2; fi
    done
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$dir"
done

export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID_OVERRIDE:-116}"
bundle="$ISAAC_ROOT/exts/omni.isaac.ml_archive/pip_prebundle"
if [[ -d "$bundle/nvidia" ]]; then
    libs=()
    for dir in "$bundle"/nvidia/*/lib "$bundle/cusparselt/lib"; do
        if [[ -d "$dir" ]]; then libs+=("$dir"); fi
    done
    if (( ${#libs[@]} )); then
        export LD_LIBRARY_PATH="$(IFS=:; echo "${libs[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    cudnn="$bundle/nvidia/cudnn/lib/libcudnn.so.9"
    if [[ -r "$cudnn" && ":${LD_PRELOAD:-}:" != *":$cudnn:"* ]]; then
        export LD_PRELOAD="$cudnn${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
fi
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$ISAAC_ROOT/exts/isaacsim.ros2.bridge/jazzy/lib"

echo "[launch_isaac] ROS_DISTRO=$ROS_DISTRO RMW=$RMW_IMPLEMENTATION ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
exec "$ISAAC_ROOT/isaac-sim.sh" "$@"
