"""연기만 보고 찾은 지점(source='smoke')의 위치 보정과 판정 보류 테스트 (ROS 없이 실행).

연기 밑동 추정은 멀수록 크게 틀리므로 tracking 은 가까이서 잰 위치를 우선하고,
연기가 났는데 파 보니 열이 없으면 verification 은 '해제' 대신 '판정 보류'로 남긴다.
"""
import pytest

from ember_vision.tracking import SuspectRegistry
from ember_vision.verification import InspectionSession, Measurement, judge


def see(reg, x, distance, t, source='smoke'):
    return reg.update([x, 0.0, 0.0], 0.5, 20.5, t, frame=t, source=source, score=0.7,
                      algorithm='yolo', distance=distance)


def test_smoke_position_follows_the_closest_views():
    """4.5 m 에서 1 m 넘게 틀렸어도 다가가며 다시 재면 가까이서 잰 위치로 맞춰진다."""
    reg = SuspectRegistry(min_hits=3)
    views = [(1.2, 4.5), (1.0, 4.2), (0.9, 3.9), (0.65, 3.3), (0.5, 2.9), (0.3, 2.4), (0.2, 2.0)]
    for i, (x, dist) in enumerate(views):
        s = see(reg, x, dist, float(i))
    assert s.state == 'suspect' and len(reg.visible()) == 1
    assert s.position[0] == pytest.approx(0.2, abs=0.05)


def test_far_smoke_does_not_pull_a_close_position_away():
    reg = SuspectRegistry(min_hits=1)
    see(reg, 0.1, 1.8, 0.0)
    for i in range(1, 10):
        s = see(reg, 0.5, 4.5, float(i))
    assert s.position[0] == pytest.approx(0.1, abs=0.05)
    assert s.hits == 10 and s.last_seen == 9.0


def test_smoke_at_the_same_distance_is_still_averaged():
    reg = SuspectRegistry(min_hits=1)
    for i in range(40):
        s = see(reg, 0.2 if i % 2 else 0.0, 2.0, float(i))
    assert s.position[0] == pytest.approx(0.1, abs=0.05)


def test_heat_position_does_not_depend_on_distance():
    near, plain = SuspectRegistry(min_hits=1), SuspectRegistry(min_hits=1)
    for i, (x, dist) in enumerate([(0.0, 1.5), (0.3, 4.0), (0.1, 2.0)]):
        a = see(near, x, dist, float(i), source='thermal')
        b = plain.update([x, 0.0, 0.0], 0.5, 20.5, float(i), frame=i)
    assert a.position[0] == pytest.approx(b.position[0])


def test_far_smoke_joins_the_heat_already_found_nearby():
    """멀리서 본 연기는 0.5 m 넘게 틀릴 수 있다: 이미 찾은 열원 옆에 중복 지점을 만들지 않는다."""
    reg = SuspectRegistry(min_hits=1)
    hot = see(reg, 0.0, 4.0, 0.0, source='thermal')
    reg.set_state(hot.id, 'confirmed')
    assert see(reg, 0.8, 4.0, 1.0).id == hot.id
    assert hot.position[0] == 0.0 and hot.state == 'confirmed'


def test_heat_takes_over_the_smoke_seen_from_far():
    reg = SuspectRegistry(min_hits=1)
    s = see(reg, 0.8, 4.0, 0.0)
    assert see(reg, 0.0, 3.5, 1.0, source='thermal').id == s.id
    assert s.source == 'thermal' and s.position[0] == 0.0


def test_close_smoke_away_from_heat_is_another_suspect():
    reg = SuspectRegistry(min_hits=1)
    hot = see(reg, 0.0, 1.5, 0.0, source='thermal')
    assert see(reg, 0.8, 1.5, 1.0).id != hot.id


def test_very_far_smoke_is_not_merged_beyond_one_meter():
    reg = SuspectRegistry(min_hits=1)
    hot = see(reg, 0.0, 8.0, 0.0, source='thermal')
    assert see(reg, 1.2, 8.0, 1.0).id != hot.id


def test_cleared_place_does_not_hide_new_findings_nearby():
    """이미 '이상 없음'인 자리는 기본 반경까지만 흡수한다. 옆의 진짜 잔불을 가리면 안 된다."""
    reg = SuspectRegistry(min_hits=1)
    s = see(reg, 0.0, 4.0, 0.0)
    reg.set_state(s.id, 'cleared')
    assert see(reg, 0.8, 4.0, 1.0, source='thermal').id != s.id
    reg = SuspectRegistry(min_hits=1)
    s = see(reg, 0.0, 4.0, 0.0)
    reg.set_state(s.id, 'cleared')
    assert see(reg, 0.8, 4.0, 1.0).id != s.id


def measured(peak_c):
    return Measurement(peak_c, peak_c - 1, 20.0, peak_c - 20.0, 320.0, 240.0, 20.0, 'projected')


def test_smoke_without_heat_after_digging_is_not_cleared():
    verdict, reason = judge(measured(21.0), measured(22.0), smoke=True)
    assert verdict == 'inconclusive' and '연기' in reason


def test_smoke_with_heat_after_digging_is_confirmed():
    assert judge(measured(21.0), measured(118.0), smoke=True)[0] == 'confirmed'


def test_place_without_smoke_is_still_cleared():
    assert judge(measured(32.0), measured(32.0))[0] == 'cleared'


def test_session_remembers_that_the_target_was_smoking():
    session = InspectionSession()
    session.start(3, measured(21.0), 1.0, '', smoke=True)
    assert session.finish(3, measured(21.5), 2.0)[0] == 'inconclusive'
