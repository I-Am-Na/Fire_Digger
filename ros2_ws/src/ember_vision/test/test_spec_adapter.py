"""ember_vision ↔ INTERFACE_SPEC.md 경계 어댑터 및 시맨틱 라벨 별칭 단위 테스트.

thermal_model의 exposed_ember/buried_ember_zone 별칭과 vision_spec_adapter_node의
PATROL 게이팅, 신규 mission_id 캐시 초기화, /ember/detected 스키마, 알고리즘 매핑을 검증한다.
"""
from ember_vision.thermal_model import ThermalParams, ThermalSimulator
from ember_vision.vision_spec_adapter_node import SpecAdapterCore


def test_thermal_model_spec_label_aliases():
    sim = ThermalSimulator(ThermalParams())
    exposed_rule = sim.rule_for('exposed_ember')
    assert exposed_rule.kind == 'exposed'
    assert 220.0 <= sim.p.ambient_c + exposed_rule.delta_k <= 380.0

    buried_rule = sim.rule_for('buried_ember_zone')
    assert buried_rule.kind == 'buried'
    assert 55.0 <= sim.p.ambient_c + buried_rule.delta_k <= 95.0

    sim.p.dug_all = True
    dug_rule = sim.rule_for('buried_ember_zone')
    assert dug_rule.kind == 'exposed'
    assert 220.0 <= sim.p.ambient_c + dug_rule.delta_k <= 380.0


def test_spec_adapter_patrol_gating_and_mission_reset():
    core = SpecAdapterCore(merge_radius_m=0.5, require_patrol=True)
    suspects = {
        'frame_id': 'map',
        'suspects': [
            {'id': 1, 'state': 'suspect', 'position': [2.0, -1.0, 0.1], 'hits': 4, 'max_dt_k': 150.0, 'last_peak_c': 165.0},
        ],
    }

    # IDLE 상태에서는 보고하지 않음
    assert core.collect_new_suspects(suspects) == []

    # PATROL 진입 시 1회 보고
    assert core.on_mission_state({'mission_id': 'm_001', 'state': 'PATROL'}) is True
    fresh = core.collect_new_suspects(suspects)
    assert len(fresh) == 1
    payload = core.build_detected_payload(fresh[0], '/tmp/a_rgb.jpg', '/tmp/a_thermal.jpg')
    core.mark_reported(fresh[0])

    expected_keys = {
        'mission_id', 'stage', 'x', 'y', 'z', 'max_temp_c', 'confidence',
        'algorithm', 'rgb_path', 'thermal_path', 'before_rgb_path',
        'before_thermal_path', 'detected_at',
    }
    assert set(payload.keys()) == expected_keys
    assert payload['mission_id'] == 'm_001'
    assert payload['stage'] == 'confirmed'
    assert payload['algorithm'] == 'opencv'
    assert 0.0 <= payload['confidence'] <= 1.0

    # 동일 미션 내 중복 보고 차단 (동일 ID 및 근접 좌표)
    assert core.collect_new_suspects(suspects) == []
    near_dup = {
        'frame_id': 'map',
        'suspects': [
            {'id': 2, 'state': 'suspect', 'position': [2.1, -1.0, 0.1], 'hits': 4, 'max_dt_k': 150.0, 'last_peak_c': 165.0},
        ],
    }
    assert core.collect_new_suspects(near_dup) == []

    # 신규 mission_id 진입 시 캐시 초기화 → 재보고 허용
    assert core.on_mission_state({'mission_id': 'm_002', 'state': 'PATROL'}) is True
    assert len(core.collect_new_suspects(suspects)) == 1


def test_spec_adapter_algorithm_request_mapping():
    core = SpecAdapterCore()
    assert core.set_algorithm('{"algorithm": "yolo"}') == (True, 'yolo', None)
    assert core.set_algorithm('{"algorithm": "opencv"}') == (True, 'threshold', None)

    ok, internal, status = core.set_algorithm('{"algorithm": "unknown"}')
    assert ok is False
    assert internal is None
    assert status['ready'] is False


def test_spec_adapter_algorithm_changes_only_after_detector_reports():
    core = SpecAdapterCore()
    core.set_algorithm('{"algorithm": "yolo"}')
    assert core.algorithm == 'opencv'        # 요청만으로는 바뀌지 않음

    status = core.on_detector_status({'algorithm': 'yolo', 'ready': True, 'message': 'ok'})
    assert status == {'algorithm': 'yolo', 'ready': True, 'message': 'ok'}
    assert core.algorithm == 'yolo'


def test_spec_adapter_reports_failed_switch_with_active_algorithm():
    core = SpecAdapterCore()
    core.set_algorithm('{"algorithm": "yolo"}')
    status = core.on_detector_status(
        {'algorithm': 'threshold', 'ready': False, 'message': 'ultralytics 없음'})
    assert status == {'algorithm': 'opencv', 'ready': False, 'message': 'ultralytics 없음'}
    assert core.algorithm == 'opencv'


def _smoke_item(**kw):
    return {'id': 1, 'state': 'suspect', 'position': [2.0, 0.0, 0.0], 'hits': 4, 'max_dt_k': 0.5,
            'last_peak_c': 20.4, 'source': 'smoke', 'score': 0.83, 'algorithm': 'yolo', **kw}


def test_smoke_only_detection_is_suspect_with_model_confidence():
    core = SpecAdapterCore()
    core.on_mission_state({'mission_id': 'm_1', 'state': 'PATROL'})
    fresh = core.collect_new_suspects({'suspects': [_smoke_item()]})
    p = core.build_detected_payload(fresh[0], '/tmp/r.jpg', '/tmp/t.jpg')
    assert (p['stage'], p['algorithm'], p['confidence']) == ('suspect', 'yolo', 0.83)


def test_model_score_is_not_used_as_confidence_of_opencv_detection():
    core = SpecAdapterCore()
    core.on_mission_state({'mission_id': 'm_1', 'state': 'PATROL'})
    item = _smoke_item(source='thermal', algorithm='threshold', max_dt_k=8.0, hits=5)
    fresh = core.collect_new_suspects({'suspects': [item]})
    p = core.build_detected_payload(fresh[0], 'r', 't')
    assert (p['algorithm'], p['confidence']) == ('opencv', 0.37)


def test_suspect_is_reported_once_more_when_heat_confirms_it():
    core = SpecAdapterCore()
    core.on_mission_state({'mission_id': 'm_1', 'state': 'PATROL'})
    core.mark_reported(core.collect_new_suspects({'suspects': [_smoke_item()]})[0])
    assert core.collect_new_suspects({'suspects': [_smoke_item()]}) == []

    hot = {'suspects': [_smoke_item(source='thermal', max_dt_k=280.0, last_peak_c=300.0)]}
    fresh = core.collect_new_suspects(hot)
    assert len(fresh) == 1 and not core.is_duplicate(fresh[0])
    assert core.build_detected_payload(fresh[0], 'r', 't')['stage'] == 'confirmed'
    core.mark_reported(fresh[0])
    assert core.collect_new_suspects(hot) == []
    assert core.collect_new_suspects({'suspects': [_smoke_item(id=9)]}) == []   # 강등 보고 없음


def test_spec_adapter_excludes_cleared_and_dedups_same_batch():
    core = SpecAdapterCore(merge_radius_m=0.5, require_patrol=True)
    core.on_mission_state({'mission_id': 'm_010', 'state': 'PATROL'})
    batch = {
        'frame_id': 'map',
        'suspects': [
            {'id': 1, 'state': 'cleared', 'position': [1.0, 1.0, 0.0], 'hits': 5, 'max_dt_k': 20.0, 'last_peak_c': 35.0},
            {'id': 2, 'state': 'suspect', 'position': [5.0, 0.0, 0.1], 'hits': 4, 'max_dt_k': 260.0, 'last_peak_c': 275.0},
            {'id': 3, 'state': 'suspect', 'position': [5.3, 0.0, 0.1], 'hits': 4, 'max_dt_k': 260.0, 'last_peak_c': 275.0},
        ],
    }
    fresh = core.collect_new_suspects(batch)
    # cleared(id=1)는 제외됨
    assert [x['id'] for x in fresh] == [2, 3]

    # id=2 보고 완료 후 같은 배치의 근접 후보 id=3(거리 0.3m < 0.5m)은 직전 재검사에서 중복 차단
    assert core.is_duplicate(fresh[0]) is False
    core.mark_reported(fresh[0])
    assert core.is_duplicate(fresh[1]) is True
