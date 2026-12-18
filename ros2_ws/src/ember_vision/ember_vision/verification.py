"""굴착 전후 재측정과 판정.

판정 규칙 (파라미터로 조정)
  0) 굴착 전·후 둘 다 '목표 지점 투영(projected)' 으로 잰 게 아니면 -> inconclusive
     (화면 최댓값으로 대신 잰 값끼리는 다른 물체일 수 있어 비교하지 않는다)
  1) 굴착 후 최고 온도가 굴착 전보다 rise_threshold_k 이상 올랐다 -> confirmed
     (덮개를 걷어내 불씨가 드러나면 지표 온도가 크게 오른다)
  2) 굴착 후에도 주변보다 abs_confirm_dt_k 이상 뜨겁다 -> confirmed
     (이미 드러나 있던 불씨)
  3) 연기를 보고 찾은 곳인데 열이 없다 -> inconclusive
     (불씨가 더 깊거나 판 자리가 빗나갔을 수 있어 '해제' 하지 않는다)
  4) 그 밖 -> cleared (햇볕 받은 바위처럼 걷어내도 그대로인 것)

InspectionSession 은 굴착 전 기록을 들고 있다가 굴착 후 측정과 짝지어 판정한다.
  - before 없이 after 가 오면 거부 (파일도 쓰지 않음)
  - after 가 before 와 같은(또는 더 오래된) 영상 프레임이면 거부 (굴착 후 영상이 아님)
  - after 에 id 가 없으면, 진행 중인 측정이 하나뿐일 때 그것을 쓴다
"""
import math
import os
from dataclasses import asdict, dataclass

import numpy as np

VERDICTS = ('confirmed', 'cleared', 'inconclusive')


class InspectionError(Exception):
    """굴착 전후 측정 순서·데이터가 맞지 않을 때."""


@dataclass
class Measurement:
    peak_c: float
    mean_c: float
    ambient_c: float
    peak_dt_k: float
    u: float
    v: float
    radius_px: float
    method: str          # 'projected' (목표 지점 투영) | 'frame_max' (화면 전체 최댓값)

    def to_dict(self):
        out = {}
        for k, v in asdict(self).items():
            if isinstance(v, float):
                v = None if not math.isfinite(v) else round(v, 3)
            out[k] = v
        return out


def measure_roi(temps, ambient_c, u, v, radius_px, method='projected', valid=None):
    """(u, v) 둘레 원형 ROI 의 최고·평균 온도. valid(H×W bool)가 있으면 그 픽셀만 잰다 (깊이 게이트 등)."""
    h, w = temps.shape
    r = max(2.0, float(radius_px))
    yy, xx = np.ogrid[:h, :w]
    roi = (xx - u) ** 2 + (yy - v) ** 2 <= r * r
    roi &= np.isfinite(temps)
    if valid is not None:
        roi &= valid
    if not roi.any():
        return None
    vals = temps[roi]
    peak = float(vals.max())
    return Measurement(peak, float(vals.mean()), float(ambient_c), peak - float(ambient_c),
                       float(u), float(v), r, method)


def measure_frame_max(temps, ambient_c, radius_px=10):
    t = np.nan_to_num(temps, nan=-1e9)
    v, u = np.unravel_index(int(np.argmax(t)), t.shape)
    return measure_roi(temps, ambient_c, float(u), float(v), radius_px, method='frame_max')


def judge(before: Measurement, after: Measurement, rise_threshold_k=5.0, abs_confirm_dt_k=30.0,
          smoke=False):
    """smoke: 열이 아니라 연기를 보고 찾은 지점인지."""
    if before.method != 'projected' or after.method != 'projected':
        return 'inconclusive', (f'목표 지점을 화면에서 잡지 못해 비교 불가 '
                                f'(전 {before.method}, 후 {after.method}). 다시 측정 필요')
    rise = after.peak_c - before.peak_c
    if rise >= rise_threshold_k:
        return 'confirmed', f'굴착 후 최고 온도 {rise:+.1f} K 상승'
    if math.isfinite(after.peak_dt_k) and after.peak_dt_k >= abs_confirm_dt_k:
        return 'confirmed', f'굴착 후에도 주변보다 {after.peak_dt_k:.1f} K 높음'
    if smoke:
        return 'inconclusive', (f'연기가 났지만 판 자리에 열이 없음 (온도 변화 {rise:+.1f} K). '
                                '더 깊거나 옆에 있을 수 있어 다시 확인 필요')
    return 'cleared', f'굴착 후 온도 변화 {rise:+.1f} K (상승 없음)'


def new_attempt_dir(root, sid, stamp):
    """suspect_<id>_<stamp>[_n] 폴더를 새로 만든다 (이전 측정을 덮어쓰지 않음)."""
    base = os.path.join(root, f'suspect_{int(sid):03d}_{stamp}')
    path, n = base, 1
    while True:
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            n += 1
            path = f'{base}_{n}'


@dataclass
class Pending:
    sid: int
    before: Measurement
    frame_stamp: float
    attempt_dir: str
    extra: dict = None
    smoke: bool = False  # 연기를 보고 찾은 지점


class InspectionSession:
    def __init__(self, rise_threshold_k=5.0, abs_confirm_dt_k=30.0):
        self.rise_threshold_k = float(rise_threshold_k)
        self.abs_confirm_dt_k = float(abs_confirm_dt_k)
        self.pending = {}

    def resolve_after_sid(self, sid):
        if sid is not None:
            return int(sid)
        if len(self.pending) == 1:
            return next(iter(self.pending))
        return None

    def start(self, sid, measurement, frame_stamp, attempt_dir, extra=None, smoke=False):
        if sid is None:
            raise InspectionError('목표 의심 지점 id 가 없습니다')
        p = Pending(int(sid), measurement, float(frame_stamp), attempt_dir, extra or {},
                    bool(smoke))
        self.pending[p.sid] = p     # 같은 id 로 before 를 다시 하면 새 기록으로 교체
        return p

    def check_finish(self, sid, frame_stamp):
        """after 를 받아도 되는지 확인만 한다 (파일 쓰기 전에 호출)."""
        if sid is None:
            raise InspectionError(
                f'after 대상이 모호합니다. id 를 지정하세요 (진행 중: {sorted(self.pending)})')
        p = self.pending.get(int(sid))
        if p is None:
            raise InspectionError(f'#{sid} 의 굴착 전 측정이 없습니다. before 를 먼저 하세요')
        if float(frame_stamp) <= p.frame_stamp:
            raise InspectionError(
                f'#{sid}: 굴착 전과 같은(또는 더 오래된) 열화상 프레임입니다. 새 영상을 기다리세요')
        return p

    def finish(self, sid, measurement, frame_stamp):
        p = self.check_finish(sid, frame_stamp)
        del self.pending[p.sid]
        verdict, reason = judge(p.before, measurement, self.rise_threshold_k,
                                self.abs_confirm_dt_k, smoke=p.smoke)
        return verdict, reason, p
