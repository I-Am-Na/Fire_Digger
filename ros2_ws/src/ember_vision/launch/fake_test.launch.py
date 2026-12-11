"""Isaac Sim 없이 전체 흐름 시험: 가짜 카메라 + 비전 노드 전부.

ros2 launch ember_vision fake_test.launch.py
ros2 launch ember_vision fake_test.launch.py time_of_day:=day
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('ember_vision')
    return LaunchDescription([
        DeclareLaunchArgument('time_of_day', default_value='night'),
        DeclareLaunchArgument('web_video', default_value='true'),
        Node(package='ember_vision', executable='fake_camera_node', output='screen'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'vision.launch.py')),
            launch_arguments={
                'use_sim_time': 'false',
                'time_of_day': LaunchConfiguration('time_of_day'),
                'web_video': LaunchConfiguration('web_video'),
                'eval': 'true',
                'ground_truth_file': os.path.join(share, 'config', 'fake_ground_truth.yaml'),
            }.items()),
    ])
