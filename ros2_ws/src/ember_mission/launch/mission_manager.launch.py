"""mission_manager 및 excavate_ember_server 통합 런치 파일.
역할: mission_manager.yaml·excavate_ember.yaml 파라미터로 미션 매니저와 굴착 액션 서버를 실행한다.
연동: ember_mission/mission_manager_node.py, excavate_ember_server_node.py, mock_capture_verify_node.py.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("ember_mission")
    mission_cfg = os.path.join(pkg_share, "config", "mission_manager.yaml")
    excavate_cfg = os.path.join(pkg_share, "config", "excavate_ember.yaml")

    use_mock_verify = LaunchConfiguration("use_mock_verify")

    return LaunchDescription([
        DeclareLaunchArgument("use_mock_verify", default_value="false"),
        Node(
            package="ember_mission",
            executable="excavate_ember_server",
            name="excavate_ember_server",
            output="screen",
            parameters=[excavate_cfg],
        ),
        Node(
            package="ember_mission",
            executable="mission_manager",
            name="mission_manager",
            output="screen",
            parameters=[mission_cfg],
        ),
        Node(
            package="ember_mission",
            executable="mock_capture_verify",
            name="mock_capture_verify",
            output="screen",
            condition=IfCondition(use_mock_verify),
        ),
    ])
