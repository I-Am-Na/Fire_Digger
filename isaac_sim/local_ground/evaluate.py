"""V2-low 지면과 그루터기 원기둥에서 사방 카메라의 합성 Depth를 만든다.
PC B의 CameraModel·히스토그램·AvoidPlanner로 기존 필터와 국소 필터를 비교한다.
맵은 시험 장면 생성에만 사용한다. ROS와 Isaac Sim은 실행하지 않는다.
"""
from dataclasses import fields
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates
import yaml

from ground_filter import filter_local_ground

SIM = Path(__file__).resolve().parents[1]
WORLD = SIM / 'postfire_world_refined_smooth_v2_low'
NAV = SIM.parent / 'ros2_ws/src/ember_navigation'
sys.path.insert(0, str(NAV))
from ember_navigation import depth_projection as dp
from ember_navigation.avoid_planner import AvoidPlanner, PlannerConfig, AVOID, GO_TO_GOAL
from ember_navigation.polar_histogram import PolarGrid, build_histogram, world_to_robot


def read(name):
    return json.loads((WORLD / name).read_text())


class Terrain:
    def __init__(self):
        meta = read('terrain_meta.json')
        self.origin = np.array([meta['origin_x'], meta['origin_y']])
        self.res = meta['resolution']
        self.z = np.load(WORLD / meta['file'])

    def height(self, xy):
        ij = (np.atleast_2d(xy) - self.origin) / self.res
        return map_coordinates(self.z, ij.T[::-1], order=1, cval=np.nan)

    def depth(self, eye, rays, limit):
        # 광축 기준으로 전진한다. 지면을 처음 통과한 두 표본 사이에서 교차점을 보간한다.
        out = np.full(len(rays), np.inf)
        active = np.arange(len(rays))
        prev = np.full(len(rays), eye[2] - self.height(eye[:2])[0])
        step = 0.05
        for d in np.arange(step, limit + step / 2, step):
            if not active.size:
                break
            p = eye + d * rays[active]
            dz = p[:, 2] - self.height(p[:, :2])
            hit = dz <= 0
            ids = active[hit]
            out[ids] = d - step * dz[hit] / (dz[hit] - prev[ids])
            prev[active] = dz
            active = active[dz > 0]
        return out


def stump_depth(eye, rays, stump, center, top):
    # 매립 원기둥의 옆면과 윗면 중 카메라에서 먼저 보이는 면을 찾는다.
    delta = eye[:2] - center
    a = np.sum(rays[:, :2] ** 2, axis=1)
    b = rays[:, :2] @ delta
    c = delta @ delta - stump['radius_m'] ** 2
    disc = b * b - a * c
    root = np.sqrt(np.maximum(disc, 0))
    entry, exit_ = (-b - root) / a, (-b + root) / a
    down = rays[:, 2] < 0
    cap = np.divide(top - eye[2], rays[:, 2], out=np.zeros_like(entry), where=down)
    t = np.maximum(entry, cap)
    valid = (disc >= 0) & (t > 0) & (t <= exit_) & (eye[2] + t * rays[:, 2] <= top + 1e-8)
    return np.where(valid, t, np.inf)


def camera(cfg, name):
    c = cfg['cameras'][name]
    cam = dp.CameraModel(name, np.array(c['xyz']), np.array(c['rpy']), cfg['pixel_stride'])
    # runtime/spot_avoid_sensors.py의 광학 설정
    f = 320 * 8.0 / 20.955
    cam.update_intrinsics(f, f, 160., 120., 320, 240)
    return cam


def cloud(terrain, cfg, cam, pos, rot, stump=None):
    eye = pos + rot @ cam.xyz
    rays = cam.rays_base @ rot.T
    depth = terrain.depth(eye, rays, cfg['max_depth'])
    if stump is not None:
        center = np.array([stump['x'], stump['y']])
        top = terrain.height(center)[0] + stump['height_m']
        depth = np.minimum(depth, stump_depth(eye, rays, stump, center, top))
    image = np.full((240, 320), np.inf, dtype=np.float32)
    image[::cam.stride, ::cam.stride] = depth.reshape(image[::cam.stride, ::cam.stride].shape)
    pts = cam.project(image, cfg['min_depth'], cfg['max_depth'])
    pts = dp.remove_self_points(pts, cfg['half_length'], cfg['half_width'], cfg['self_filter_margin'])
    return dp.base_to_world(pts, rot, pos)


def decision(cfg, xy, pos, yaw):
    grid = PolarGrid(cfg['num_bins'])
    rel = world_to_robot(xy, *pos[:2], yaw)
    hist = build_histogram(rel, grid, cfg['max_depth'], cfg['hist_percentile'], cfg['hist_min_points'])
    params = {f.name: cfg[f.name] for f in fields(PlannerConfig) if f.name != 'max_range'}
    planner = AvoidPlanner(PlannerConfig(max_range=cfg['max_depth'], **params))
    planner.set_goal(*(pos[:2] + 4 * np.array([np.cos(yaw), np.sin(yaw)])))
    return planner.step(hist, *pos[:2], yaw, 0.).state


def main():
    cfg = yaml.safe_load((NAV / 'config/depth_avoid_nav.yaml').read_text())['depth_avoid_nav_node']['ros__parameters']
    terrain = Terrain()
    cams = [camera(cfg, name) for name in cfg['camera_names']]
    bounds = cfg['obstacle_min_height'], cfg['obstacle_max_height']
    timings = []

    def compare(points, pos):
        fixed = dp.filter_obstacle_height(points, cfg['ground_z'], *bounds)
        start = perf_counter()
        local = filter_local_ground(points, pos, cfg['base_height'], *bounds)
        timings.append(1000 * (perf_counter() - start))
        return fixed, local

    def xy(points):
        return dp.voxel_downsample_xy(points[:, :2], cfg['voxel_size'])

    total = 0
    false_points = np.zeros(2, dtype=int)
    blocked = np.zeros(2, dtype=int)
    spawns = read('spawn_points.json')['points']
    for s in spawns:
        pos = np.array([s['x'], s['y'], s['z'] + cfg['base_height']])
        results = [[], []]
        for cam in cams:
            pts = cloud(terrain, cfg, cam, pos, np.eye(3))
            total += len(pts)
            for i, filtered in enumerate(compare(pts, pos)):
                false_points[i] += len(filtered)
                results[i].append(xy(filtered))
        for i, frames in enumerate(results):
            blocked[i] += decision(cfg, np.vstack(frames), pos, 0.) != GO_TO_GOAL
    print('기존 / 국소')
    print('지면 중 장애물로 남은 점', false_points, '/', total, 100 * false_points / total, '%')
    print('평탄·경사 지면만 있는 장면에서 직진하지 않은 출발점', blocked, '/', len(spawns))

    avoided = np.zeros(2, dtype=int)
    combined = np.zeros(2, dtype=int)
    cases = 0
    for stump in read('world_gt.json')['stumps']:
        center = np.array([stump['x'], stump['y']])
        for yaw in np.arange(4) * np.pi / 2:
            rot = dp.rpy_to_matrix(0., 0., yaw)
            base = center - 1.8 * rot[:2, 0]
            z = terrain.height(base)[0]
            if not np.isfinite(z):
                continue
            pos = np.r_[base, z + cfg['base_height']]
            pts = cloud(terrain, cfg, cams[0], pos, rot, stump)
            other = [compare(cloud(terrain, cfg, cam, pos, rot, stump), pos) for cam in cams[1:]]
            cases += 1
            for i, filtered in enumerate(compare(pts, pos)):
                # 지면 오탐으로 우회한 경우를 그루터기 검출로 세지 않는다.
                distance = np.linalg.norm(filtered[:, :2] - center, axis=1)
                obj = filtered[distance <= stump['radius_m'] + 1e-5]
                ok = decision(cfg, xy(obj), pos, yaw) == AVOID
                avoided[i] += ok
                all_xy = np.vstack([xy(filtered)] + [xy(frame[i]) for frame in other])
                combined[i] += decision(cfg, all_xy, pos, yaw) == AVOID
                if i and not ok:
                    print('국소 미우회', stump['id'], np.rad2deg(yaw), len(obj))
    print('그루터기 표본만으로 AVOID 진입', avoided, '/', cases)
    print('사방 지면과 그루터기 전체 표본에서 AVOID 진입', combined, '/', cases)
    print('국소 필터 프레임당 ms p50/p95', np.percentile(timings, [50, 95]))
    if blocked[1] or avoided[1] != cases or combined[1] != cases or not cases:
        raise SystemExit('국소 필터 회귀 확인 필요')


if __name__ == '__main__':
    main()
