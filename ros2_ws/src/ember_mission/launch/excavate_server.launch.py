"""/excavate_ember Action 서버 런치 파일.
역할: excavate_ember.yaml 파라미터를 로드해 excavate_ember_server 노드를 실행한다.
연동: ember_mission/excavate_ember_server, config/excavate_ember.yaml.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    use_sim_time = LaunchConfiguration("use_sim_time")
    params_file = PathJoinSubstitution([
        FindPackageShare("ember_mission"),
        "config",
        "excavate_ember.yaml",
    ])

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        Node(
            package="ember_mission",
            executable="excavate_ember_server",
            name="excavate_ember_server",
            output="screen",
            parameters=[params_file, {"use_sim_time": use_sim_time}],
        ),
    ])
