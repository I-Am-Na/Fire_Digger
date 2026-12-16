"""inspection_node 가 연기로 찾은 지점을 열이 없다고 해제하지 않는지 보는 테스트 (ROS 2 를 source 해야 실행).

노드에 의심 지점 목록과 열화상을 직접 넣고 before/after 측정을 돌려 /inspection/result 내용을 확인한다.
"""
import json
import os

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import CameraInfo  # noqa: E402
from std_msgs.msg import Header, String  # noqa: E402

from ember_vision.image_utils import numpy_to_imgmsg  # noqa: E402
from ember_vision.inspection_node import InspectionNode  # noqa: E402


@pytest.fixture
def node(tmp_path, monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '77')
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    monkeypatch.setenv('HOME', str(tmp_path))            # 측정 사진이 실제 홈 폴더에 쌓이지 않게
    monkeypatch.setenv('ROS_LOG_DIR', os.path.join(str(tmp_path), 'log'))
    rclpy.init()
    n = InspectionNode()
    n.set_parameters([Parameter('max_frame_age_s', value=0.0)])
    n._on_info(CameraInfo(width=640, height=480, k=[500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]))
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = 'map', 'cam'
    tf.transform.rotation.w = 1.0
    n.tf_buffer.set_transform_static(tf, 'test')
    n.sent = []
    n.pub_res.publish = lambda msg: n.sent.append(json.loads(msg.data))
    yield n
    n.destroy_node()
    rclpy.shutdown()


def suspects(node, *sources):
    """같은 지점이 sources 순서대로 관측된 것처럼 목록을 보낸다."""
    for source in sources:
        node._on_suspects(String(data=json.dumps({'frame_id': 'map', 'suspects': [
            {'id': 1, 'state': 'suspect', 'position': [0.0, 0.0, 2.0], 'source': source}]})))


def dig_without_heat(node):
    for sec, phase in ((10, 'before'), (20, 'after')):
        header = Header(frame_id='cam')
        header.stamp.sec = sec
        node.latest['thermal'] = numpy_to_imgmsg(np.full((480, 640), 20.0, np.float32), '32FC1', header)
        ok, text = node.capture(phase, 1)
        assert ok, text
    return node.sent[-1]['verdict']


def test_smoking_place_without_heat_is_inconclusive(node):
    suspects(node, 'smoke')
    assert dig_without_heat(node) == 'inconclusive'


def test_smoke_is_remembered_after_slight_heat_was_seen(node):
    suspects(node, 'smoke', 'thermal')
    assert dig_without_heat(node) == 'inconclusive'


def test_warm_place_without_smoke_is_cleared(node):
    suspects(node, 'thermal')
    assert dig_without_heat(node) == 'cleared'
