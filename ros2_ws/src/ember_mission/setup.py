"""ember_mission ROS 2 Python 패키지 빌드 설정.
역할: /excavate_ember Action 서버 노드 및 설정 YAML·런치 파일을 설치한다.
연동: ember_interfaces(ExcavateEmber), /cmd_vel, /odom, /spot/back/depth, /excavate/arm_*.
"""

from glob import glob
import os
from setuptools import find_packages, setup

package_name = "ember_mission"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Fire_Digger Team",
    maintainer_email="rokey@fire-digger.local",
    description="Fire_Digger excavation action server and mission FSM",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "excavate_ember_server = ember_mission.excavate_ember_server_node:main",
            "mission_manager = ember_mission.mission_manager_node:main",
            "mock_capture_verify = ember_mission.mock_capture_verify_node:main",
        ],
    },
)
