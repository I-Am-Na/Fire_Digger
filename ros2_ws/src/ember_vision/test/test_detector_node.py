"""hotspot_detector_node 가 잘린 열을 의심 지점으로 등록하지 않는지 보는 테스트 (ROS 2 를 source 해야 실행).

노드에 열화상·깊이 메시지를 직접 넣고 의심 지점 목록과 /hotspot/detections 내용을 확인한다.
TF 없이 돌리려고 target_frame 과 이미지 frame_id 를 같은 값으로 둔다.
"""
import json
import os

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import CameraInfo  # noqa: E402
from std_msgs.msg import Header  # noqa: E402

from ember_vision.detection import Blob  # noqa: E402
from ember_vision.hotspot_detector_node import HotspotDetectorNode  # noqa: E402
from ember_vision.image_utils import numpy_to_imgmsg  # noqa: E402

W, H = 640, 480


@pytest.fixture
def node():
    os.environ.update(ROS_DOMAIN_ID='77', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    rclpy.init()
    n = HotspotDetectorNode()
    n.set_parameters([Parameter('target_frame', value='cam')])
    n._on_info(CameraInfo(width=W, height=H, k=[500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]))
    n.sent = []
    n.pub_det.publish = lambda msg: n.sent.append(json.loads(msg.data))
    yield n
    n.destroy_node()
    rclpy.shutdown()


def feed(node, u, frames=4):
    """(u, 240) 에 뜨거운 점이 있는 벽을 몇 프레임 보여 준다 -> 마지막 프레임의 탐지 결과."""
    v, x = np.mgrid[:H, :W]
    temps = (20.0 + 60.0 * np.exp(-((x - u) ** 2 + (v - 240) ** 2) / 200.0)).astype(np.float32)
    depth = np.full((H, W), 2.0, np.float32)
    for i in range(frames):
        header = Header(frame_id='cam')
        header.stamp.sec = 100 + i
        node._on_frame(numpy_to_imgmsg(temps, '32FC1', header), numpy_to_imgmsg(depth, '32FC1', header))
    return node.sent[-1]['detections']


def test_hotspot_in_full_view_becomes_a_suspect(node):
    found = feed(node, 320)
    assert [s.state for s in node.registry.visible()] == ['suspect']
    assert found[0]['suspect_id'] is not None


def test_cut_off_heat_is_reported_but_not_registered(node):
    found = feed(node, 2)
    assert len(found) == 1 and found[0]['p_map'] is not None and found[0]['suspect_id'] is None
    assert not node.registry.visible()


def test_cut_off_check_can_be_turned_off(node):
    assert node.set_parameters([Parameter('reject_cut_off', value=False)])[0].successful
    feed(node, 2)
    assert len(node.registry.visible()) == 1


def test_smoke_position_is_corrected_while_approaching(node):
    """노드가 연기까지의 거리를 넘겨, 멀리서 틀리게 잡은 위치가 가까이서 잰 값으로 바뀐다."""
    class SmokeOnly:
        name, needs_rgb = 'yolo', False

        def detect(self, temps, _valid):
            core = np.zeros((H, W), bool)
            core[240, self.u] = True
            return 20.0, temps - 20.0, [Blob(
                u=float(self.u), v=240.0, peak_u=self.u, peak_v=240, area_px=900, peak_c=20.0,
                peak_dt_k=0.0, mean_dt_k=0.0, bbox=(self.u - 15, 200, 30, 40), core_mask=core,
                score=0.8, source='smoke')]

    node.detector = SmokeOnly()
    for i, (depth, u) in enumerate([(4.0, 370), (3.0, 370), (2.0, 345), (4.0, 370)]):   # x 0.4 0.3 0.1 0.4
        node.detector.u = u
        header = Header(frame_id='cam')
        header.stamp.sec = 100 + i
        node._on_frame(numpy_to_imgmsg(np.full((H, W), 20.0, np.float32), '32FC1', header),
                       numpy_to_imgmsg(np.full((H, W), depth, np.float32), '32FC1', header))
    assert [round(float(s.position[0]), 2) for s in node.registry.visible()] == [0.1]
