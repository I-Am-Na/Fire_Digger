"""PC B 2차 통합 일괄 실행 launch: 주행·비전·미션/굴착·웹 브리지를 한 터미널에서 기동한다.
연동: ember_navigation, ember_vision, ember_mission, ember_bridge 의 각 launch 를 그대로 include 한다.
사용: ros2 launch ~/Fire_Digger/ros2_ws/pc_b_bringup.launch.py web_ip:=<웹 PC IP>
"""
import os

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

GROUND_TRUTH = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), '..', 'isaac_sim',
    'postfire_world_refined_smooth_v2_low', 'effects_litter', 'embers_gt.json')


def include(package, launch_file, **args):
    """scoped 그룹으로 감싸 launch 끼리 같은 이름의 인자(params_file 등)가 섞이지 않게 한다."""
    source = PythonLaunchDescriptionSource(
        PathJoinSubstitution([FindPackageShare(package), 'launch', launch_file]))
    return GroupAction([IncludeLaunchDescription(
        source, launch_arguments={'use_sim_time': 'true', **args}.items())])


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('web_ip', description='웹 백엔드 PC 의 IP'),
        DeclareLaunchArgument('ground_truth_file', default_value=os.path.normpath(GROUND_TRUTH),
                              description='가상 열화상 열원 위치 파일 (PC A 씬과 같은 배치)'),

        # 혼자 시험할 때만 FIRE_DIGGER_DOMAIN_ID 로 바꾼다. 팀 연동 기본값은 116.
        SetEnvironmentVariable('ROS_DOMAIN_ID', os.environ.get('FIRE_DIGGER_DOMAIN_ID') or '116'),
        SetEnvironmentVariable('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp'),
        SetEnvironmentVariable('ROS_AUTOMATIC_DISCOVERY_RANGE', 'SUBNET'),

        include('ember_navigation', 'depth_avoid_nav.launch.py'),
        include('ember_vision', 'vision.launch.py',
                ground_truth_file=LaunchConfiguration('ground_truth_file')),
        include('ember_mission', 'mission_manager.launch.py'),
        include('ember_bridge', 'bridge.launch.py',
                backend_http_url=['http://', LaunchConfiguration('web_ip'), ':8000']),
    ])
