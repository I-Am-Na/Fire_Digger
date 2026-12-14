from glob import glob

from setuptools import find_packages, setup

package_name = 'ember_vision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/tools', glob('tools/*')),
        ('share/' + package_name + '/docs', glob('docs/*')),
        # YOLO 가중치는 Git 에 없다. 패키지 폴더에 best.pt 를 두고 빌드하면 함께 설치된다
        ('share/' + package_name + '/models', glob('best.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='B (vision/detection)',
    maintainer_email='todo@example.com',
    description='Virtual thermal camera, hotspot detection and dig verification',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'thermal_sim_node = ember_vision.thermal_sim_node:main',
            'hotspot_detector_node = ember_vision.hotspot_detector_node:main',
            'inspection_node = ember_vision.inspection_node:main',
            'fake_camera_node = ember_vision.fake_camera_node:main',
            'eval_node = ember_vision.eval_node:main',
            'dataset_recorder_node = ember_vision.dataset_recorder_node:main',
            'vision_spec_adapter_node = ember_vision.vision_spec_adapter_node:main',
        ],
    },
)
