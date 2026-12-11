"""
send_waypoints: /follow_waypoints 액션 테스트용 CLI 클라이언트 (mission_manager가 보내는 것과 동일한 goal).
사용: ros2 run ember_navigation send_waypoints 5,0 10,3 15,0 [--loops N] [--frame map]
피드백(current_waypoint)과 결과(missed_waypoints, error_msg)를 출력하고, 성공 시 종료코드 0을 반환한다.
"""
from __future__ import annotations

import argparse
import sys

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import FollowWaypoints
from rclpy.action import ActionClient
from rclpy.node import Node


def _parse_point(text: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in text.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'"{text}" is not "x,y"') from exc
    return x, y


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description='Send waypoints to /follow_waypoints')
    parser.add_argument('points', nargs='+', type=_parse_point, help='x,y (map frame, m)')
    parser.add_argument('--loops', type=int, default=0)
    parser.add_argument('--frame', default='map')
    parser.add_argument('--action', default='/follow_waypoints')
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = Node('send_waypoints')
    client = ActionClient(node, FollowWaypoints, args.action)
    try:
        if not client.wait_for_server(timeout_sec=10.0):
            node.get_logger().error(f'{args.action} server not available')
            return 2
        goal = FollowWaypoints.Goal()
        goal.number_of_loops = args.loops
        for x, y in args.points:
            ps = PoseStamped()
            ps.header.frame_id = args.frame
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.w = 1.0
            goal.poses.append(ps)

        send = client.send_goal_async(
            goal, feedback_callback=lambda fb: node.get_logger().info(
                f'current_waypoint = {fb.feedback.current_waypoint}'))
        rclpy.spin_until_future_complete(node, send)
        handle = send.result()
        if not handle.accepted:
            node.get_logger().error('goal rejected')
            return 3
        node.get_logger().info(f'goal accepted: {len(goal.poses)} waypoints')
        res_future = handle.get_result_async()
        rclpy.spin_until_future_complete(node, res_future)
        res = res_future.result()
        missed = [m.index for m in res.result.missed_waypoints]
        node.get_logger().info(
            f'status={res.status} missed={missed} error_code={res.result.error_code} '
            f'msg="{res.result.error_msg}"')
        return 0 if res.status == GoalStatus.STATUS_SUCCEEDED and not missed else 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
