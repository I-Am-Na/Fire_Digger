#!/usr/bin/env bash
# PC A Isaac Sim 실행 스크립트: ROS 2 Bridge 내장 jazzy 라이브러리 경로 + DDS 환경변수 설정 후 실행.
# 해결: "ROS2 Bridge startup failed" (libament_index_cpp.so not found) — 시스템 /opt/ros 는 source 하지 않음.
# 연동: ROS_DOMAIN_ID=116 (팀 결정, PC B 동일), RMW rmw_fastrtps_cpp (INTERFACE_SPEC 0.1).
set -euo pipefail

ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaacsim}"

export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID_OVERRIDE:-116}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$ISAAC_ROOT/exts/isaacsim.ros2.bridge/jazzy/lib"

echo "[launch_isaac] ROS_DISTRO=$ROS_DISTRO RMW=$RMW_IMPLEMENTATION ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
exec "$ISAAC_ROOT/isaac-sim.sh" "$@"
