"""
ember_navigation 패키지 빌드 설정 (ament_python).
노드: depth_avoid_nav_node(국소 회피 + /follow_waypoints), fake_sim_node(테스트용), send_waypoints(CLI).
launch/, config/, config/scenarios/ 파일을 share 디렉터리에 설치한다.
"""
from glob import glob

from setuptools import find_packages, setup

package_name = 'ember_navigation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rviz')),
        ('share/' + package_name + '/config/scenarios', glob('config/scenarios/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='soeun0127',
    maintainer_email='soeun0127@users.noreply.github.com',
    description='Depth-only local obstacle avoidance for Spot (Fire_Digger phase 1)',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'depth_avoid_nav_node = ember_navigation.depth_avoid_nav_node:main',
            'fake_sim_node = ember_navigation.fake_sim_node:main',
            'send_waypoints = ember_navigation.send_waypoints:main',
        ],
    },
)
