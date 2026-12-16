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


def test_new_mission_drops_suspects_from_before_it(node):
    """미션 1·IDLE 때 쌓인 지점은 미션 2 가 시작되면 사라지고, 목록에 지금 미션 id 가 붙는다."""
    from std_msgs.msg import String
    lists = []
    node.pub_sus.publish = lambda msg: lists.append(json.loads(msg.data))
    node._on_mission_state(String(data=json.dumps({'mission_id': 'm1', 'state': 'PATROL'})))
    feed(node, 320)
    old_id = node.registry.visible()[0].id
    node._on_mission_state(String(data=json.dumps({'mission_id': 'm1', 'state': 'IDLE'})))
    assert len(node.registry.visible()) == 1            # 같은 미션이 끝난 것만으로는 지우지 않는다
    node._on_mission_state(String(data=json.dumps({'mission_id': 'm2', 'state': 'PATROL'})))
    assert node.registry.visible() == []
    assert lists[-1] == {'frame_id': 'cam', 'mission_id': 'm2', 'suspects': []}
    feed(node, 320)
    assert node.registry.visible()[0].id > old_id       # 이전 미션의 id 를 다시 쓰지 않는다


def test_debug_image_draws_the_smoke_box_up_to_the_top_of_the_plume(node):
    """연기 모델은 기둥 아래(300~400)만 잡지만 화면에는 기둥 꼭대기(100)까지 연기 박스를 그린다."""
    from ember_vision.hotspot_detector_node import SMOKE_COLOR
    v, u = np.mgrid[:H, :W]
    a = (0.7 * ((v >= 100) & (v <= 400)) * np.exp(-(u - 320) ** 2 / 400.0))[..., None]
    bgr = ((1 - a) * np.array((120, 150, 185)) + a * np.array((250, 235, 215))).astype(np.uint8)
    blob = Blob(u=320.0, v=390.0, peak_u=320, peak_v=390, area_px=900, peak_c=20.0, peak_dt_k=0.0,
                mean_dt_k=0.0, bbox=(280, 300, 80, 100), score=0.8, source='smoke')
    img = node._debug_image(np.full((H, W), 20.0, np.float32), 20.0, [blob],
                            [{'suspect_id': None, 'depth_m': 2.0}], bgr)
    smoke_edge = np.all(img == SMOKE_COLOR, axis=2)
    assert smoke_edge[100:250].any()                     # 모델 박스 윗변(300) 훨씬 위까지
    assert smoke_edge[399:402, 280:360].any()            # 밑변은 그대로
