"""map 좌표계에서 의심 지점을 합치고 상태를 관리한다.

상태: candidate -> suspect -> (inspecting) -> confirmed | cleared
  candidate : 몇 프레임만 보인 것. min_hits 번 넘게 보이면 suspect 로 승격.
  confirmed / cleared : 판정이 끝난 지점. 위치를 고정하고, 근처 재탐지는
                        이 지점에 흡수돼 새 의심 지점이 생기지 않는다.
연기만 보고 잡은 위치는 멀수록 크게 틀리므로, 가장 가까이서 잰 위치를 우선한다.
새 mission_id(/mission/state)가 오면 탐지 노드가 reset() 으로 이전 미션·IDLE 때 쌓인 지점을 비운다.
"""
from dataclasses import dataclass

import numpy as np

FINAL_STATES = ('confirmed', 'cleared')
SMOKE_SAME_RANGE = 1.15         # 가장 가까이서 본 거리의 이 배수까지는 같은 거리로 보고 평균낸다
SMOKE_ERROR_RATIO = 0.3         # 연기로 잰 위치의 오차 한계 = 거리 x 이 값 (MuJoCo 에서 2~4 m 관측의 90%)
SMOKE_ERROR_MAX_M = 1.0

STATE_COLOR = {  # 마커·디버그 영상 색 (r, g, b)
    'candidate': (0.6, 0.6, 0.6),
    'suspect': (1.0, 0.85, 0.0),
    'inspecting': (1.0, 0.5, 0.0),
    'confirmed': (1.0, 0.0, 0.0),
    'cleared': (0.0, 0.8, 0.2),
    'inconclusive': (0.4, 0.5, 1.0),
}
DEFAULT_COLOR = (1.0, 1.0, 1.0)


def mission_update(current_id, state_msg):
    """/mission/state JSON -> (현재 mission_id, 새 미션이 시작됐는지).

    새 mission_id 가 오면 시작으로 본다. 끝난 뒤 IDLE 에서도 직전 mission_id 가 오므로 그대로 두고,
    부팅 직후처럼 IDLE 에 mission_id 가 null 이면 미션 없음(None)으로 돌린다.
    vision_spec_adapter_node 도 같은 규칙을 써서 두 노드가 같은 미션을 가리키게 한다.
    """
    mid = state_msg.get('mission_id')
    mid = mid if isinstance(mid, str) and mid else None
    if mid is not None and mid != current_id:
        return mid, True
    if mid is None and str(state_msg.get('state') or 'IDLE') == 'IDLE':
        return None, False
    return current_id, False


def state_from_result(result):
    """/inspection/result JSON -> 의심 지점의 새 상태 (모르는 값이면 None)."""
    verdict = result.get('verdict')
    if verdict in FINAL_STATES:
        return verdict
    if verdict == 'inconclusive':
        return 'suspect'           # 다시 측정할 수 있게 되돌림
    if verdict is None and result.get('status') == 'inspecting':
        return 'inspecting'
    return None


@dataclass
class Suspect:
    id: int
    position: np.ndarray
    hits: int
    first_seen: float
    last_seen: float
    max_dt_k: float
    last_peak_c: float
    state: str = 'candidate'
    last_frame: object = None
    source: str = 'thermal'        # 'smoke' 는 RGB 연기만 보인 지점. 한 번 뜨거우면 'thermal' 로 고정
    score: float = None            # 학습 모델 신뢰도 최댓값 (OpenCV 만 썼으면 None)
    algorithm: str = 'threshold'   # 마지막으로 이 지점을 탐지한 알고리즘
    distance: float = float('inf')  # 연기로 위치를 잰 가장 가까운 거리 (m)

    def to_dict(self):
        return {
            'id': self.id,
            'state': self.state,
            'position': [round(float(x), 3) for x in self.position],
            'hits': self.hits,
            'max_dt_k': round(self.max_dt_k, 2),
            'last_peak_c': round(self.last_peak_c, 2),
            'first_seen': round(self.first_seen, 3),
            'last_seen': round(self.last_seen, 3),
            'source': self.source,
            'score': None if self.score is None else round(self.score, 3),
            'algorithm': self.algorithm,
        }


class SuspectRegistry:
    def __init__(self, merge_radius_m=0.5, min_hits=3, candidate_timeout_s=5.0,
                 position_alpha=0.3):
        self.merge_radius_m = float(merge_radius_m)
        self.min_hits = int(min_hits)
        self.candidate_timeout_s = float(candidate_timeout_s)
        self.alpha = float(position_alpha)
        self._items = {}
        self._next_id = 1

    def configure(self, merge_radius_m=None, min_hits=None, candidate_timeout_s=None):
        if merge_radius_m is not None:
            self.merge_radius_m = float(merge_radius_m)
        if min_hits is not None:
            self.min_hits = int(min_hits)
        if candidate_timeout_s is not None:
            self.candidate_timeout_s = float(candidate_timeout_s)

    def update(self, position, peak_dt_k, peak_c, t, frame=None, source='thermal', score=None,
               algorithm='threshold', distance=None):
        """frame: 같은 영상 프레임 표시값. 한 프레임에서 여러 blob 이 같은 지점에
        붙어도 hit 는 한 번만 센다.
        distance: 카메라에서 잰 거리(m). 연기만 본 지점의 위치 보정에 쓴다."""
        position = np.asarray(position, dtype=np.float64)
        best, best_d = None, float('inf')
        for s in self._items.values():
            d = float(np.linalg.norm(s.position[:2] - position[:2]))  # 수평 거리
            if d < best_d and d <= self._merge_radius(s, source, distance):
                best, best_d = s, d
        if best is not None:
            if frame is None or best.last_frame != frame:
                best.hits += 1
            best.last_frame = frame
            best.last_seen = t
            best.max_dt_k = max(best.max_dt_k, float(peak_dt_k))
            best.algorithm = algorithm
            if score is not None:
                best.score = float(score) if best.score is None else max(best.score, float(score))
            # 열로 잡은 위치·온도가 연기 밑동 추정보다 정확하다: 연기만 본 프레임은 덮어쓰지 않는다
            first_heat = best.source == 'smoke' and source == 'thermal'
            if source == 'thermal' or best.source == 'smoke':
                best.last_peak_c = float(peak_c)
                if best.state not in FINAL_STATES and best.state != 'inspecting':
                    a = 1.0 if first_heat else self.alpha
                    if source == 'smoke' and distance is not None:
                        a = self._smoke_weight(best, float(distance))
                    best.position = (1 - a) * best.position + a * position
            if first_heat:
                best.source = 'thermal'
            if best.state == 'candidate' and best.hits >= self.min_hits:
                best.state = 'suspect'
            return best
        s = Suspect(self._next_id, position, 1, t, t, float(peak_dt_k), float(peak_c),
                    last_frame=frame, source=source, algorithm=algorithm,
                    score=None if score is None else float(score))
        if source == 'smoke' and distance is not None:
            s.distance = float(distance)
        if self.min_hits <= 1:
            s.state = 'suspect'
        self._items[s.id] = s
        self._next_id += 1
        return s

    def _merge_radius(self, s, source, distance):
        """새 관측을 s 와 같은 지점으로 볼 반경. 연기로 잰 위치는 거리에 비례해 넓힌다.

        '이상 없음'인 자리는 넓히지 않는다. 옆에 있는 진짜 잔불을 가리면 안 되기 때문이다.
        """
        if source != 'smoke':        # 열로 잰 위치는 정확하다: 오차는 s 쪽에만 있다
            movable = s.source == 'smoke' and s.state not in FINAL_STATES + ('inspecting',)
            distance = s.distance if movable else None
        if distance is None or not np.isfinite(distance) or s.state == 'cleared':
            return self.merge_radius_m
        return max(self.merge_radius_m, min(SMOKE_ERROR_RATIO * distance, SMOKE_ERROR_MAX_M))

    def _smoke_weight(self, s, distance):
        """연기로 잰 새 위치의 반영 비율: 더 가까우면 새 값으로 바꾸고, 더 멀면 무시한다."""
        if distance > SMOKE_SAME_RANGE * s.distance:
            return 0.0
        closer = distance < 0.98 * s.distance
        s.distance = min(s.distance, distance)
        return 1.0 if closer else self.alpha

    def prune(self, t):
        for s in self._items.values():
            if s.last_seen > t:      # Isaac stop/play 등으로 시계가 되돌아감
                s.last_seen = t
        for sid in [k for k, s in self._items.items()
                    if s.state == 'candidate' and t - s.last_seen > self.candidate_timeout_s]:
            del self._items[sid]

    def reset(self):
        """모든 지점을 지운다. id 는 이어서 매겨, 이전 미션의 id 와 겹치지 않게 한다."""
        self._items.clear()

    def set_state(self, sid, state):
        s = self._items.get(int(sid))
        if s is not None:
            s.state = state
        return s

    def get(self, sid):
        return self._items.get(int(sid))

    def all(self):
        return list(self._items.values())

    def visible(self):
        """candidate 를 뺀 목록 (대시보드·미션 관리에 넘길 것)."""
        return [s for s in self._items.values() if s.state != 'candidate']
