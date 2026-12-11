"""ember_bridge ament_python 패키지 설치 및 api_bridge_node 엔트리포인트 정의.

launch/bridge.launch.py 및 config/bridge.yaml을 패키지 share 디렉터리에 설치하고,
api_bridge_node 실행 스크립트를 등록한다.
"""
from glob import glob

from setuptools import find_packages, setup

package_name = 'ember_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='D (web/bridge)',
    maintainer_email='todo@example.com',
    description='ROS 2 to FastAPI WebSocket/REST bridge (api_bridge_node) for Fire_Digger',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'api_bridge_node = ember_bridge.api_bridge_node:main',
        ],
    },
)
