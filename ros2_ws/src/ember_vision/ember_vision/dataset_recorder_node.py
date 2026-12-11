"""dataset_recorder_node: Isaac 이 도는 동안 YOLO 학습 데이터를 자동으로 모은다.

열화상(thermal_sim_node 출력)을 탐지기와 **같은 전처리**로 이미지로 바꾸고,
같은 시각의 세그멘테이션 마스크에서 YOLO 라벨을 만든다.
  클래스 0 hotspot, 1 false_positive (rock, ash)

구독  seg_topic, labels_topic, thermal_topic (시각 동기), depth_topic (무효 픽셀 마스크)
발행  preview_topic (bgr8, 라벨 박스를 그린 확인용 영상)
서비스 ~/set_recording (std_srvs/SetBool)  녹화 일시정지/재개
저장  <output_dir>/images/{train,val}/f000123.png, labels/.../f000123.txt, data.yaml
      다시 실행하면 번호를 이어서 저장한다 (기존 데이터를 덮지 않음).
"""
import json

import cv2
import numpy as np
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import SetBool

from .image_utils import guarded, imgmsg_to_numpy, numpy_to_imgmsg
from .ros_main import run
from .thermal_model import ThermalSimulator, parse_semantic_labels
from .yolo_utils import (CLASS_NAMES, DatasetWriter, labels_from_segmentation,
                         random_thermal_params, thermal_to_yolo_input)

BOX_COLORS = [(0, 0, 255), (0, 200, 0)]   # hotspot 빨강, false_positive 초록 (BGR)


def draw_labels(img, rows):
    out = img.copy()
    h, w = out.shape[:2]
    for c, x, y, bw, bh in rows:
        p1 = (int((x - bw / 2) * w), int((y - bh / 2) * h))
        p2 = (int((x + bw / 2) * w), int((y + bh / 2) * h))
        cv2.rectangle(out, p1, p2, BOX_COLORS[c % 2], 2)
        cv2.putText(out, CLASS_NAMES[c], (p1[0], max(12, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, BOX_COLORS[c % 2], 1, cv2.LINE_AA)
    return out


class DatasetRecorderNode(Node):
    def __init__(self):
        super().__init__('dataset_recorder_node')
        dp = self.declare_parameter
        dp('seg_topic', '/camera/semantic_segmentation')
        dp('labels_topic', '/camera/semantic_labels')
        dp('thermal_topic', '/thermal/image_raw')
        dp('depth_topic', '/camera/depth')
        dp('preview_topic', '/dataset/preview')
        dp('output_dir', '~/wildfire_dataset')
        dp('save_period_s', 0.5)          # 이 간격(시뮬레이션 시간)마다 한 장
        dp('max_images', 0)               # 0 = 제한 없음
        dp('keep_empty_ratio', 0.2)       # 라벨 없는 프레임은 이 비율만 저장 (배경 학습용)
        dp('min_area_px', 20)
        dp('hot_min_dt_k', 1.0)           # 이보다 안 뜨거운 열원은 라벨 안 함
        dp('fp_min_dt_k', 2.0)            # 이보다 안 뜨거운 바위는 라벨 안 함 (밤의 바위)
        dp('fp_labels', ['rock', 'ash'])
        dp('block_size', 10)              # train/val 을 block_size 장 묶음 단위로 8:2 분할
        dp('val_every', 5)
        dp('recording', True)
        # true 면 받은 열화상 대신 세그멘테이션에서 온도를 직접 만들되, 주변 온도·낮/밤·잡음·
        # 덮개 두께를 매번 바꿔 다양한 데이터를 만든다 (카메라가 거의 안 움직일 때 유용)
        dp('randomize_thermal', False)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.writer = DatasetWriter(g('output_dir'), g('block_size'), g('val_every'))
        self.id_to_label = {}
        self.last_depth = None
        self.last_saved_t = None
        self.recording = bool(g('recording'))
        self.rng = np.random.default_rng()
        self.n_empty = 0

        self.create_subscription(String, g('labels_topic'), self._on_labels, qos_profile_sensor_data)
        self.create_subscription(Image, g('depth_topic'), self._on_depth, qos_profile_sensor_data)
        self.sub_seg = Subscriber(self, Image, g('seg_topic'), qos_profile=qos_profile_sensor_data)
        self.sub_th = Subscriber(self, Image, g('thermal_topic'), qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([self.sub_seg, self.sub_th], 10, 0.02)
        self.sync.registerCallback(self._on_frame)
        self.pub_prev = self.create_publisher(Image, g('preview_topic'), 1)
        self.create_service(SetBool, '~/set_recording', self._on_set_recording)
        self.create_timer(10.0, self._log_progress)
        self.get_logger().info(
            f'데이터셋 녹화 {"시작" if self.recording else "대기"}: {self.writer.root} '
            f'(이미 {self.writer.count}장, {g("save_period_s")} s 마다 저장)')

    def _p(self, n):
        return self.get_parameter(n).value

    def _on_set_recording(self, req, res):
        self.recording = bool(req.data)
        res.success = True
        res.message = f'녹화 {"재개" if self.recording else "일시정지"} ({self.writer.count}장)'
        self.get_logger().info(res.message)
        return res

    @guarded
    def _on_labels(self, msg):
        self.id_to_label = parse_semantic_labels(json.loads(msg.data))

    def _on_depth(self, msg):
        self.last_depth = msg

    def _log_progress(self):
        self.get_logger().info(
            f'[dataset] 총 {self.writer.count}장 (이번 실행 train {self.writer.n_train}, '
            f'val {self.writer.n_val}, 빈 프레임 {self.n_empty}) {"녹화 중" if self.recording else "일시정지"}')

    @guarded
    def _on_frame(self, seg_msg, th_msg):
        if not self.recording or not self.id_to_label:
            return
        max_n = int(self._p('max_images'))
        if max_n and self.writer.count >= max_n:
            if self.recording:
                self.recording = False
                self.get_logger().info(f'max_images({max_n}) 도달, 녹화를 멈춥니다')
            return
        t = Time.from_msg(th_msg.header.stamp).nanoseconds * 1e-9
        if self.last_saved_t is not None and abs(t - self.last_saved_t) < self._p('save_period_s'):
            return

        seg = imgmsg_to_numpy(seg_msg)
        temps = imgmsg_to_numpy(th_msg).astype(np.float32)
        if seg.shape != temps.shape:
            self.get_logger().warn('세그멘테이션과 열화상 해상도가 다릅니다', throttle_duration_sec=10.0)
            return
        valid = None
        if self.last_depth is not None:
            d = imgmsg_to_numpy(self.last_depth)
            if d.shape == temps.shape:
                valid = np.isfinite(d) & (d > 0)

        if self._p('randomize_thermal'):
            sim = ThermalSimulator(random_thermal_params(self.rng))
            temps = sim.render(seg, self.id_to_label, valid)

        rows = labels_from_segmentation(
            seg, self.id_to_label, temps, valid, int(self._p('min_area_px')),
            float(self._p('hot_min_dt_k')), float(self._p('fp_min_dt_k')),
            tuple(x.lower() for x in self._p('fp_labels') if x))
        self.last_saved_t = t
        if not rows:
            if self.rng.random() >= float(self._p('keep_empty_ratio')):
                return
            self.n_empty += 1
        img = thermal_to_yolo_input(temps, valid)
        self.writer.add(img, rows)
        if self.pub_prev.get_subscription_count() > 0:
            self.pub_prev.publish(numpy_to_imgmsg(draw_labels(img, rows), 'bgr8', th_msg.header))


def main(args=None):
    run(DatasetRecorderNode, args)


if __name__ == '__main__':
    main()
