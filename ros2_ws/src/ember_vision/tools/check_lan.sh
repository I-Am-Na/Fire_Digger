#!/usr/bin/env bash
# 비전 노드를 돌릴 PC 에서 실행: Isaac 토픽이 LAN 으로 제대로 들어오는지 확인
# 사용: bash check_lan.sh [카메라 네임스페이스=/camera]
NS=${1:-/camera}
T=6   # 토픽별 측정 시간(초)

echo "== 환경 =="
echo "ROS_DISTRO=$ROS_DISTRO ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-<없음,0>} RMW=${RMW_IMPLEMENTATION:-<기본>}"
echo "ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE:-<기본>} ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-<없음>}"
ip -4 -brief addr | grep -v '^lo'
echo "rmem_max=$(cat /proc/sys/net/core/rmem_max)  (권장 2147483647)"

echo; echo "== 보이는 노드 =="
timeout 5 ros2 node list

echo; echo "== 토픽 존재 =="
TOPICS=$(timeout 5 ros2 topic list)
for t in /clock /tf /tf_static $NS/rgb $NS/depth $NS/semantic_segmentation $NS/semantic_labels $NS/camera_info; do
  if echo "$TOPICS" | grep -qx "$t"; then echo "  OK   $t"; else echo "  없음 $t"; fi
done

echo; echo "== 주기 (목표 10-15 Hz) =="
for t in $NS/rgb $NS/depth $NS/semantic_segmentation /clock; do
  echo "-- $t"; timeout $T ros2 topic hz "$t" 2>/dev/null | grep -m1 "average rate" || echo "   측정 안 됨"
done

echo; echo "== 대역폭 =="
for t in $NS/rgb $NS/depth $NS/semantic_segmentation; do
  echo "-- $t"; timeout $T ros2 topic bw "$t" 2>/dev/null | grep -m1 -E "B/s" || echo "   측정 안 됨"
done

echo; echo "== TF (map <- 카메라) =="
FRAME=$(timeout 5 ros2 topic echo --once --field header.frame_id $NS/camera_info 2>/dev/null | head -1)
echo "camera frame_id: ${FRAME:-<못 읽음>}"
[ -n "$FRAME" ] && timeout 5 ros2 run tf2_ros tf2_echo map "$FRAME" 2>&1 | grep -m3 -E "Translation|Rotation|exception|Invalid"
