"""
Isaac Sim 없이 회피 노드를 폐루프 검증하는 테스트 launch: fake_sim_node + map→odom TF + depth_avoid_nav_node (+ RViz).
시나리오: config/scenarios/{single_tree,forest,dead_end}.yaml (나무 배치·시작 위치·자동 목표).
사용: ROS_DOMAIN_ID=120 ros2 launch ember_navigation fake_sim_test.launch.py scenario:=single_tree rviz:=true
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('ember_navigation')
    nav_params = PathJoinSubstitution([pkg, 'config', 'depth_avoid_nav.yaml'])
    fake_params = PathJoinSubstitution([pkg, 'config', 'fake_sim.yaml'])
    scenario = PathJoinSubstitution(
        [pkg, 'config', 'scenarios', PythonExpression(["'", LaunchConfiguration('scenario'),
                                                       "' + '.yaml'"])])

    return LaunchDescription([
        DeclareLaunchArgument('scenario', default_value='single_tree',
                              description='single_tree | forest | dead_end'),
        DeclareLaunchArgument('rviz', default_value='false'),

        Node(
            package='ember_navigation', executable='fake_sim_node',
            name='fake_sim_node', output='screen', emulate_tty=True,
            parameters=[fake_params, scenario]),

        Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='map_to_odom_tf', output='screen',
            arguments=['--frame-id', 'map', '--child-frame-id', 'odom'],
            parameters=[{'use_sim_time': True}]),

        # 실전 파라미터 위에 가짜 시뮬레이터 카메라 정의·시나리오 목표를 덮어쓴다
        Node(
            package='ember_navigation', executable='depth_avoid_nav_node',
            name='depth_avoid_nav_node', output='screen', emulate_tty=True,
            parameters=[nav_params, fake_params, scenario, {'use_sim_time': True}]),

        Node(
            package='rviz2', executable='rviz2', name='rviz2', output='log',
            arguments=['-d', PathJoinSubstitution([pkg, 'config', 'avoid_debug.rviz'])],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
