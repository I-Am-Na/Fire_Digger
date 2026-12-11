"""코드 리뷰에서 나온 문제를 재현하는 테스트 (ROS 없이 실행)."""
import array
import ast
import math
import pathlib

import numpy as np
import pytest

from ember_vision.verification import (InspectionError, InspectionSession, Measurement,
                                          judge)

PKG = pathlib.Path(__file__).resolve().parents[1] / 'ember_vision'


def _m(peak, method='projected', ambient=15.0):
    return Measurement(peak, peak, ambient, peak - ambient, 10.0, 10.0, 5.0, method)


# --- Critical 1: 기본값 없는 타입 선언 파라미터는 Jazzy 에서 get 시 예외 ---------------
def test_no_parameter_declared_without_default():
    bad = []
    for f in PKG.glob('*_node.py'):
        for node in ast.walk(ast.parse(f.read_text(encoding='utf-8'))):
            if (isinstance(node, ast.Call) and getattr(node.func, 'id', getattr(node.func, 'attr', ''))
                    in ('dp', 'declare_parameter') and len(node.args) >= 2):
                if 'Parameter.Type' in ast.unparse(node.args[1]):
                    bad.append(f'{f.name}:{node.lineno}')
    assert not bad, f'기본값 없이 선언된 파라미터: {bad}'


# --- Important 2: Image.data 는 array('B') 로 넣어야 빠르다 --------------------------
def test_image_bytes_packed_as_uint8_array():
    from ember_vision.image_utils import pack_bytes
    out = pack_bytes(np.zeros((4, 4), np.float32))
    assert isinstance(out, array.array) and out.typecode == 'B' and len(out) == 64


# --- Minor: NaN 이 JSON 에 들어가면 브라우저 JSON.parse 가 실패 ----------------------
def test_json_dumps_safe_replaces_nan_and_inf():
    import json
    from ember_vision.image_utils import dumps_safe
    s = dumps_safe({'a': float('nan'), 'b': [1.0, float('inf')], 'c': np.float32(2.5)})
    assert json.loads(s) == {'a': None, 'b': [1.0, None], 'c': 2.5}
    assert 'NaN' not in s


# --- Important 3b: 측정 방식이 다르면 판정하지 않는다 ---------------------------------
@pytest.mark.parametrize('mb,ma', [('frame_max', 'projected'), ('projected', 'frame_max'),
                                   ('frame_max', 'frame_max')])
def test_judge_inconclusive_unless_both_projected(mb, ma):
    verdict, _ = judge(_m(25.0, mb), _m(165.0, ma))
    assert verdict == 'inconclusive'


def test_judge_still_works_when_both_projected():
    assert judge(_m(25.0), _m(165.0))[0] == 'confirmed'
    assert judge(_m(27.0), _m(27.1))[0] == 'cleared'


# --- Important 3a/3c, 4: 굴착 전후 세션 --------------------------------------------
def test_after_without_before_is_refused():
    s = InspectionSession()
    with pytest.raises(InspectionError):
        s.finish(3, _m(30.0), frame_stamp=5.0)


def test_after_reuses_single_pending_target_when_id_missing():
    s = InspectionSession()
    s.start(3, _m(25.0), frame_stamp=1.0, attempt_dir='/x/a')
    assert s.resolve_after_sid(None) == 3
    s.start(4, _m(25.0), frame_stamp=1.0, attempt_dir='/x/b')
    assert s.resolve_after_sid(None) is None      # 두 개면 모호
    assert s.resolve_after_sid(4) == 4


def test_after_on_same_or_older_frame_is_refused_and_kept_pending():
    s = InspectionSession()
    s.start(3, _m(25.0), frame_stamp=10.0, attempt_dir='/x/a')
    with pytest.raises(InspectionError):
        s.finish(3, _m(25.0), frame_stamp=10.0)   # 같은 프레임 = 굴착 전 영상
    assert 3 in s.pending                          # 다시 시도 가능
    verdict, _, p = s.finish(3, _m(160.0), frame_stamp=12.0)
    assert verdict == 'confirmed' and p.attempt_dir == '/x/a' and 3 not in s.pending


def test_unique_attempt_dirs(tmp_path):
    from ember_vision.verification import new_attempt_dir
    a = new_attempt_dir(str(tmp_path), 3, stamp='120000')
    b = new_attempt_dir(str(tmp_path), 3, stamp='120000')
    assert a != b and pathlib.Path(a).is_dir() and pathlib.Path(b).is_dir()


# --- Important 6: 판정 문자열 화이트리스트, 색은 float -----------------------------
def test_state_from_result_whitelist_and_float_colors():
    from ember_vision.tracking import STATE_COLOR, state_from_result
    assert state_from_result({'suspect_id': 1, 'verdict': 'confirmed'}) == 'confirmed'
    assert state_from_result({'suspect_id': 1, 'verdict': 'inconclusive'}) == 'suspect'
    assert state_from_result({'suspect_id': 1, 'status': 'inspecting'}) == 'inspecting'
    assert state_from_result({'suspect_id': 1, 'verdict': 'garbage'}) is None
    assert all(isinstance(c, float) for rgb in STATE_COLOR.values() for c in rgb)


# --- Minor: 한 프레임에서 두 blob 이 같은 지점에 붙으면 hit 는 1 ---------------------
def test_registry_counts_one_hit_per_frame():
    from ember_vision.tracking import SuspectRegistry
    r = SuspectRegistry(min_hits=3)
    r.update([1.0, 0, 0], 8, 25, t=1.0, frame=1)
    s = r.update([1.1, 0, 0], 8, 25, t=1.0, frame=1)
    assert s.hits == 1 and s.state == 'candidate'


# --- Minor: Isaac stop/play 로 시간이 되돌아가도 후보 정리가 된다 ---------------------
def test_registry_prune_after_clock_reset():
    from ember_vision.tracking import SuspectRegistry
    r = SuspectRegistry(min_hits=5, candidate_timeout_s=2.0)
    r.update([1.0, 0, 0], 8, 25, t=100.0)
    r.prune(1.0)            # 시계가 0 근처로 되돌아감
    r.prune(4.0)            # 그로부터 3 s 지남
    assert r.all() == []


# --- Minor: 런타임에 병합 반경 등을 바꾸면 반영된다 -------------------------------
def test_registry_configure_updates_settings():
    from ember_vision.tracking import SuspectRegistry
    r = SuspectRegistry(merge_radius_m=0.5, min_hits=3)
    r.configure(merge_radius_m=2.0, min_hits=1)
    assert r.merge_radius_m == 2.0 and r.min_hits == 1


# --- Important 5: 콜백 예외로 노드가 죽지 않게 ------------------------------------
def test_guarded_logs_and_swallows_exceptions():
    from ember_vision.image_utils import guarded
    logs = []

    class FakeLogger:
        def error(self, m, **kw):
            logs.append(m)

    class N:
        def get_logger(self):
            return FakeLogger()

        @guarded
        def cb(self, x):
            raise ValueError('bad encoding')

    assert N().cb(1) is None
    assert logs and 'bad encoding' in logs[0]


def test_write_image_raises_on_failure(tmp_path):
    from ember_vision.image_utils import write_image
    with pytest.raises(OSError):
        write_image(str(tmp_path / 'no_such_dir' / 'x.png'), np.zeros((4, 4, 3), np.uint8))
    p = tmp_path / 'ok.png'
    write_image(str(p), np.zeros((4, 4, 3), np.uint8))
    assert p.exists()


def test_measure_nan_ambient_gives_none_dt_in_dict():
    from ember_vision.verification import measure_roi
    t = np.full((20, 20), 30.0, np.float32)
    m = measure_roi(t, float('nan'), 10, 10, 3)
    assert m is not None and math.isnan(m.peak_dt_k)
    assert m.to_dict()['peak_dt_k'] is None
