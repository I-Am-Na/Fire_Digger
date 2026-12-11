"""
실전(Isaac Sim 연동, PC B) 주행 launch: map→odom 정적 항등 TF + depth_avoid_nav_node.
제공: /cmd_vel, /follow_waypoints(mission_manager 연동), /avoid/state, /avoid/polar | 입력: 사방 depth, /odom, /clock.
사용: ros2 launch ember_navigation depth_avoid_nav.launch.py [params_file:=...] [extra_params_file:=...]
extra_params_file은 params_file 위에 덮어쓸 YAML(예: 카메라 장착 정의)로, 비워 두면 사용하지 않는다.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _avoid_node(context):
    params = [LaunchConfiguration('params_file').perform(context)]
    extra = LaunchConfiguration('extra_params_file').perform(context).strip()
    if extra:
        params.append(extra)
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    params.append({'use_sim_time': use_sim_time})
    return [Node(
        package='ember_navigation', executable='depth_avoid_nav_node',
        name='depth_avoid_nav_node', output='screen', emulate_tty=True,
        parameters=params)]


def generate_launch_description():
    pkg = FindPackageShare('ember_navigation')
    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=PathJoinSubstitution([pkg, 'config', 'depth_avoid_nav.yaml'])),
        DeclareLaunchArgument('extra_params_file', default_value='',
                              description='params_file 위에 덮어쓸 추가 YAML (선택)'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument(
            'publish_map_tf', default_value='true',
            description='INTERFACE_SPEC 0.2: map→odom 정적 항등 TF 발행 (다른 launch에서 이미 발행하면 false)'),

        Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='map_to_odom_tf', output='screen',
            arguments=['--frame-id', 'map', '--child-frame-id', 'odom'],
            parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}],
            condition=IfCondition(LaunchConfiguration('publish_map_tf'))),

        OpaqueFunction(function=_avoid_node),
    ])
