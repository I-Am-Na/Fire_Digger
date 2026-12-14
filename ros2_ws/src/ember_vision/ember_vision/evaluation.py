"""3D 좌표 오차·탐지율·오탐 평가 (ROS 무관 로직).

정답(ground truth)은 Isaac 에서 뽑은 물체 위치 목록:
  [{'label': 'hotspot_3cm', 'position': [x, y, z]}, {'label': 'rock', ...}, ...]
label 이 hotspot·exposed_ember·buried_ember 로 시작하면 '진짜 열원', 그 밖(rock 등)은 '오탐 유도물'.
"""
import math
import os

import numpy as np

SOURCE_PREFIXES = ('hotspot', 'exposed_ember', 'buried_ember')


def is_true_source(label):
    return str(label).lower().startswith(SOURCE_PREFIXES)


def load_gt_file(path):
    """정답 위치 파일 -> [{'label', 'position'}].

    tools/isaac_export_ground_truth.py 의 YAML 과 isaac_sim/embers_gt.json 을 모두 읽는다.
    """
    import yaml
    with open(os.path.expanduser(path), encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}          # JSON 도 YAML 로 읽힌다
    out = [{'label': g['label'], 'position': [float(v) for v in g['position']]}
           for g in data.get('ground_truth') or []]
    out += [{'label': e.get('label') or data.get('label', 'exposed_ember'),
             'position': [float(e[k]) for k in 'xyz']} for e in data.get('embers') or []]
    return out


def world_to_map(p_world, map_origin_in_world):
    """map 원점이 Isaac world 의 (x, y, z, yaw_deg) 에 있을 때 world 좌표 -> map 좌표."""
    x, y, z, yaw_deg = map_origin_in_world
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    d = np.asarray(p_world, dtype=float) - np.array([x, y, z])
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])


def parse_gt_strings(items):
    """["hotspot_3cm:2.0,0.3,0.0", ...] -> [{'label', 'position'}]"""
    out = []
    for it in items or []:
        if not it:
            continue
        label, _, xyz = it.rpartition(':')
        vals = [float(v) for v in xyz.split(',')]
        out.append({'label': label or 'hotspot', 'position': (vals + [0.0] * 3)[:3]})
    return out


def nearest(p, gts, radius_m):
    """수평 거리 기준 가장 가까운 정답 index 와 거리. 반경 밖이면 (None, d)."""
    best, best_d = None, float('inf')
    for i, g in enumerate(gts):
        d = math.hypot(p[0] - g['position'][0], p[1] - g['position'][1])
        if d < best_d:
            best, best_d = i, d
    return (best, best_d) if best_d <= radius_m else (None, best_d)


def evaluate_suspects(gts, suspects, radius_m=1.0):
    """누적 의심 지점 목록과 정답을 비교.

    returns dict: per_gt(정답별 탐지 여부·오차), recall(진짜 열원 탐지율),
                  false_positive(정답 열원과 안 맞는 의심 지점 수: 바위 등),
                  err_xy_mean/max, err_3d_mean/max (m)
    """
    per_gt = [{'label': g['label'], 'position': list(g['position']), 'detected': False,
               'suspect_id': None, 'state': None, 'err_xy_m': None, 'err_3d_m': None}
              for g in gts]
    fp = []
    for s in suspects:
        p = s['position']
        i, _ = nearest(p, gts, radius_m)
        if i is None or not is_true_source(gts[i]['label']):
            fp.append({'suspect_id': s['id'], 'state': s.get('state'),
                       'matched_label': gts[i]['label'] if i is not None else None})
            if i is None:
                continue
        g = per_gt[i]
        exy = math.hypot(p[0] - g['position'][0], p[1] - g['position'][1])
        e3 = float(np.linalg.norm(np.asarray(p) - np.asarray(g['position'])))
        if g['err_xy_m'] is None or exy < g['err_xy_m']:
            g.update(detected=True, suspect_id=s['id'], state=s.get('state'),
                     err_xy_m=round(exy, 3), err_3d_m=round(e3, 3))
    true_gt = [g for g in per_gt if is_true_source(g['label'])]
    found = [g for g in true_gt if g['detected']]
    exy = [g['err_xy_m'] for g in found]
    e3 = [g['err_3d_m'] for g in found]
    return {
        'per_gt': per_gt,
        'true_sources': len(true_gt),
        'detected': len(found),
        'recall': round(len(found) / len(true_gt), 3) if true_gt else None,
        'false_positive': len(fp),
        'false_positive_list': fp,
        'err_xy_mean_m': round(float(np.mean(exy)), 3) if exy else None,
        'err_xy_max_m': round(float(np.max(exy)), 3) if exy else None,
        'err_3d_mean_m': round(float(np.mean(e3)), 3) if e3 else None,
        'err_3d_max_m': round(float(np.max(e3)), 3) if e3 else None,
    }


class FrameErrorAccumulator:
    """프레임별 탐지(p_map)의 정답 대비 오차를 모아 평균·표준편차·최대를 낸다."""

    def __init__(self, gts, radius_m=1.0):
        self.gts = gts
        self.radius_m = radius_m
        self.errs = {i: [] for i in range(len(gts))}

    def add(self, p_map):
        i, _ = nearest(p_map, self.gts, self.radius_m)
        if i is None:
            return None
        e = float(np.linalg.norm(np.asarray(p_map) - np.asarray(self.gts[i]['position'])))
        self.errs[i].append(e)
        return e

    def summary(self):
        allv = [e for v in self.errs.values() for e in v]
        per = []
        for i, v in self.errs.items():
            per.append({'label': self.gts[i]['label'], 'n': len(v),
                        'mean_m': round(float(np.mean(v)), 3) if v else None,
                        'std_m': round(float(np.std(v)), 3) if v else None,
                        'max_m': round(float(np.max(v)), 3) if v else None})
        return {'n': len(allv),
                'mean_m': round(float(np.mean(allv)), 3) if allv else None,
                'std_m': round(float(np.std(allv)), 3) if allv else None,
                'p95_m': round(float(np.percentile(allv, 95)), 3) if allv else None,
                'max_m': round(float(np.max(allv)), 3) if allv else None,
                'per_gt': per}
