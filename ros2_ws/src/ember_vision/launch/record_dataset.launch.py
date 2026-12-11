"""YOLO 학습 데이터 녹화: thermal_sim + dataset_recorder (+ 확인용 영상).

Isaac 카메라 토픽만 나오면 바로 쓸 수 있다 (TF·좌표 검증 불필요).
ros2 launch ember_vision record_dataset.launch.py
ros2 launch ember_vision record_dataset.launch.py time_of_day:=day output_dir:=~/wildfire_dataset
ros2 launch ember_vision record_dataset.launch.py use_fake:=true use_sim_time:=false   # Isaac 없이 시험
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _str(name):
    return ParameterValue(LaunchConfiguration(name), value_type=str)


def generate_launch_description():
    params = os.path.join(get_package_share_directory('ember_vision'), 'config', 'vision.yaml')
    sim_time = {'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'),
                                               value_type=bool)}
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('use_fake', default_value='false'),
        DeclareLaunchArgument('time_of_day', default_value='night'),
        DeclareLaunchArgument('output_dir', default_value='~/wildfire_dataset'),
        DeclareLaunchArgument('save_period_s', default_value='0.5'),
        DeclareLaunchArgument('web_video', default_value='true'),
        Node(package='ember_vision', executable='fake_camera_node', output='screen',
             condition=IfCondition(LaunchConfiguration('use_fake'))),
        Node(package='ember_vision', executable='thermal_sim_node', output='screen',
             parameters=[params, sim_time, {'time_of_day': _str('time_of_day')}]),
        Node(package='ember_vision', executable='dataset_recorder_node', output='screen',
             parameters=[sim_time, {
                 'output_dir': _str('output_dir'),
                 'save_period_s': ParameterValue(LaunchConfiguration('save_period_s'),
                                                 value_type=float)}]),
        Node(package='web_video_server', executable='web_video_server', output='screen',
             condition=IfCondition(LaunchConfiguration('web_video'))),
    ])
