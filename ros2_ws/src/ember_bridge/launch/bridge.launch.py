"""PC B api_bridge_node 실행 launch 파일 (use_sim_time:=true 기본).

연동: /odom, /mission/*, /ember/detected, /vision/* ↔ 개인 PC FastAPI(/ws/ros, POST /api/embers).
사용: ros2 launch ember_bridge bridge.launch.py backend_http_url:=http://<WEB_IP>:8000
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('ember_bridge'), 'config', 'bridge.yaml'
    )
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument(
            'backend_http_url',
            default_value='http://127.0.0.1:8000',
            description='개인 PC FastAPI 백엔드 주소 (예: http://192.168.0.20:8000)',
        ),
        DeclareLaunchArgument(
            'backend_ws_url',
            default_value='',
            description='비워 두면 backend_http_url에서 /ws/ros 자동 유도',
        ),
        Node(
            package='ember_bridge',
            executable='api_bridge_node',
            name='api_bridge_node',
            output='screen',
            emulate_tty=True,
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'use_sim_time': ParameterValue(
                        LaunchConfiguration('use_sim_time'), value_type=bool
                    ),
                    'backend_http_url': ParameterValue(
                        LaunchConfiguration('backend_http_url'), value_type=str
                    ),
                    'backend_ws_url': ParameterValue(
                        LaunchConfiguration('backend_ws_url'), value_type=str
                    ),
                },
            ],
        ),
    ])
