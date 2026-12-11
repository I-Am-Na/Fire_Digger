"""eval_node: 3D 좌표 오차·탐지율·오탐을 Isaac 정답 위치와 비교해 기록한다.

정답 입력 (둘 중 하나)
  ground_truth_file : tools/isaac_export_ground_truth.py 가 만든 YAML
  ground_truth      : ["hotspot_3cm:2.0,0.3,0.0", "rock:2.6,-0.7,0.0"]  (map 좌표)
정답이 Isaac world 좌표면 map_origin_in_world = [x, y, z, yaw_deg] 로 map 좌표로 바꾼다.
  (map 원점이 Isaac world 의 어디인지는 Nav2 담당과 맞출 것. 0 이면 world == map)

구독  /hotspot/suspects, /hotspot/detections, /hotspot/stats
발행  /eval/summary (String JSON, period_s 마다)
저장  <output_dir>/eval_<시각>.json (마지막 요약, 주기적으로 덮어씀)
      <output_dir>/eval_<시각>_frames.csv (프레임별 오차: 시각, 라벨, 오차 m)
"""
import csv
import json
import os
import time

from rclpy.node import Node
from std_msgs.msg import String

from .image_utils import dumps_safe, guarded
from .evaluation import (FrameErrorAccumulator, evaluate_suspects, nearest, parse_gt_strings,
                         world_to_map)
from .ros_main import run


def load_gt_file(path):
    import yaml
    with open(os.path.expanduser(path), encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    return [{'label': g['label'], 'position': [float(v) for v in g['position']]}
            for g in data.get('ground_truth', [])]


class EvalNode(Node):
    def __init__(self):
        super().__init__('eval_node')
        dp = self.declare_parameter
        dp('suspects_topic', '/hotspot/suspects')
        dp('detections_topic', '/hotspot/detections')
        dp('stats_topic', '/hotspot/stats')
        dp('summary_topic', '/eval/summary')
        dp('ground_truth_file', '')
        dp('ground_truth', [''])          # [''] = 없음 (타입만 선언하면 Jazzy 에서 예외)
        dp('map_origin_in_world', [0.0, 0.0, 0.0, 0.0])
        dp('match_radius_m', 1.0)
        dp('period_s', 5.0)
        dp('output_dir', os.path.expanduser('~/wildfire_snapshots/eval'))
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        gts = load_gt_file(g('ground_truth_file')) if g('ground_truth_file') else []
        gts += parse_gt_strings(g('ground_truth'))
        origin = list(g('map_origin_in_world'))
        if any(origin):
            for gt in gts:
                gt['position'] = [float(v) for v in world_to_map(gt['position'], origin)]
        if not gts:
            self.get_logger().error('정답 위치가 없습니다. ground_truth_file 또는 ground_truth 를 주세요.')
        self.gts = gts
        self.radius = float(g('match_radius_m'))
        self.acc = FrameErrorAccumulator(gts, self.radius)
        self.suspects = []
        self.stats = None

        out = os.path.expanduser(g('output_dir'))
        os.makedirs(out, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.json_path = os.path.join(out, f'eval_{stamp}.json')
        self.csv_f = open(os.path.join(out, f'eval_{stamp}_frames.csv'), 'w',
                          newline='', encoding='utf-8')
        self.csv = csv.writer(self.csv_f)
        self.csv.writerow(['stamp', 'label', 'err_3d_m', 'err_xy_m', 'peak_dt_k', 'depth_m'])

        self.create_subscription(String, g('suspects_topic'), self._on_suspects, 10)
        self.create_subscription(String, g('detections_topic'), self._on_detections, 50)
        self.create_subscription(String, g('stats_topic'), self._on_stats, 10)
        self.pub = self.create_publisher(String, g('summary_topic'), 10)
        self.create_timer(float(g('period_s')), self._report)
        self.get_logger().info(f'평가 시작: 정답 {len(gts)}개 '
                               f"({', '.join(x['label'] for x in gts)}) -> {self.json_path}")

    def _on_suspects(self, msg):
        try:
            self.suspects = json.loads(msg.data)['suspects']
        except (json.JSONDecodeError, KeyError):
            pass

    def _on_stats(self, msg):
        try:
            self.stats = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    @guarded
    def _on_detections(self, msg):
        try:
            d = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        for det in d.get('detections', []):
            p = det.get('p_map')
            if p is None:
                continue
            e = self.acc.add(p)
            if e is None:
                continue
            i, exy = nearest(p, self.gts, self.radius)
            self.csv.writerow([d.get('stamp'), self.gts[i]['label'], round(e, 4), round(exy, 4),
                               det.get('peak_dt_k'), det.get('depth_m')])

    def summary(self):
        return {
            'suspects': evaluate_suspects(self.gts, self.suspects, self.radius),
            'frames': self.acc.summary(),
            'perf': self.stats,
        }

    def _write(self, s):
        with open(self.json_path, 'w', encoding='utf-8') as f:
            f.write(dumps_safe(s))
        self.csv_f.flush()

    @guarded
    def _report(self):
        s = self.summary()
        self.pub.publish(String(data=dumps_safe(s)))
        self._write(s)
        sp, fr = s['suspects'], s['frames']
        fps = s['perf']['fps'] if s['perf'] else None
        self.get_logger().info(
            f"[eval] 탐지 {sp['detected']}/{sp['true_sources']}, 오탐 {sp['false_positive']}, "
            f"지점 오차 평균 {sp['err_3d_mean_m']} m (최대 {sp['err_3d_max_m']}), "
            f"프레임 오차 평균 {fr['mean_m']}±{fr['std_m']} m (n={fr['n']}), FPS {fps}")

    def destroy_node(self):
        # 종료 시에는 발행하지 않고 파일만 쓴다 (컨텍스트가 이미 닫혔을 수 있음)
        try:
            self._write(self.summary())
        except Exception as e:  # noqa: BLE001
            print(f'[eval_node] 마지막 요약 저장 실패: {e!r}')
        finally:
            self.csv_f.close()
        super().destroy_node()


def main(args=None):
    run(EvalNode, args)


if __name__ == '__main__':
    main()
