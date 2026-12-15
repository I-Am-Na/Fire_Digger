"""비전·탐지 노드 실행: thermal_sim + hotspot_detector + inspection (+ web_video_server).

ros2 launch ember_vision vision.launch.py
ros2 launch ember_vision vision.launch.py time_of_day:=day web_video:=false
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _str(name):
    return ParameterValue(LaunchConfiguration(name), value_type=str)


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('ember_vision'), 'config', 'vision.yaml')
    params = LaunchConfiguration('params_file')
    sim_time = {'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'),
                                               value_type=bool)}

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              description='Isaac Sim 의 /clock 사용 (가짜 카메라면 false)'),
        DeclareLaunchArgument('time_of_day', default_value='night',
                              description='night | day (day 면 바위 오탐 발생)'),
        DeclareLaunchArgument('web_video', default_value='true'),
        DeclareLaunchArgument('web_video_port', default_value='8080'),
        DeclareLaunchArgument('output_dir', default_value=os.path.expanduser(
            '~/wildfire_snapshots')),
        DeclareLaunchArgument('eval', default_value='false',
                              description='3D 오차·FPS 평가 노드 실행'),
        DeclareLaunchArgument('ground_truth_file', default_value='',
                              description='정답 위치 파일(YAML 또는 embers_gt.json). 평가와 열 확산의 열원 위치에 사용'),
        DeclareLaunchArgument('snapshot_http', default_value='false',
                              description='스냅샷 폴더를 HTTP 로 공유 (기본 false: 1차는 api_bridge 업로드 사용)'),
        DeclareLaunchArgument('snapshot_http_port', default_value='8081'),
        DeclareLaunchArgument('snapshot_url_base', default_value='',
                              description='예: http://192.168.10.12:8081 (이 PC 의 LAN 주소)'),
        DeclareLaunchArgument('spec_adapter', default_value='true',
                              description='INTERFACE_SPEC 경계 어댑터(/ember/detected, /mission/state, /vision/*) 실행'),
        DeclareLaunchArgument('spec_snapshot_dir', default_value='/tmp/fire_digger_snapshots',
                              description='/ember/detected 로컬 스냅샷 임시 저장 경로'),
        DeclareLaunchArgument('default_stage', default_value='auto',
                              description='auto: 온도 판정(지중 잔불→suspect 굴착, 노출 잔불→confirmed) | '
                                          'suspect / confirmed: 열화상 탐지 전체 강제'),

        Node(package='ember_vision', executable='thermal_sim_node', output='screen',
             parameters=[params, sim_time,
                         {'time_of_day': _str('time_of_day'),
                          'ground_truth_file': _str('ground_truth_file')}]),
        Node(package='ember_vision', executable='hotspot_detector_node', output='screen',
             parameters=[params, sim_time]),
        Node(package='ember_vision', executable='inspection_node', output='screen',
             parameters=[params, sim_time,
                         {'output_dir': _str('output_dir'),
                          'snapshot_url_base': _str('snapshot_url_base')}]),
        Node(package='ember_vision', executable='vision_spec_adapter_node', output='screen',
             condition=IfCondition(LaunchConfiguration('spec_adapter')),
             parameters=[params, sim_time,
                         {'snapshot_dir': _str('spec_snapshot_dir'),
                          'default_stage': _str('default_stage')}]),
        Node(package='ember_vision', executable='eval_node', output='screen',
             condition=IfCondition(LaunchConfiguration('eval')),
             parameters=[sim_time,
                         {'ground_truth_file': _str('ground_truth_file'),
                          'output_dir': ParameterValue(PathJoinSubstitution(
                              [LaunchConfiguration('output_dir'), 'eval']), value_type=str)}]),
        ExecuteProcess(
            cmd=['python3', '-m', 'http.server', LaunchConfiguration('snapshot_http_port'),
                 '--directory', LaunchConfiguration('output_dir')],
            output='log', condition=IfCondition(LaunchConfiguration('snapshot_http'))),
        Node(package='web_video_server', executable='web_video_server', output='screen',
             condition=IfCondition(LaunchConfiguration('web_video')),
             parameters=[{'port': ParameterValue(LaunchConfiguration('web_video_port'),
                                                 value_type=int)}]),
    ])
