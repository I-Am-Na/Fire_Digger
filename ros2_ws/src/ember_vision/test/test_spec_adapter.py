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


def test_capture_verify_first_dig_immediate_confirm():
    core = SpecAdapterCore(default_stage='suspect', expose_confirm_temp_c=180.0, expose_confirm_dt_k=120.0)
    core.on_mission_state({'mission_id': 'm_200', 'state': 'APPROACH'})

    ok, verified, _, payload = core.handle_capture_verify(
        mode='BEFORE_EXCAVATE',
        mission_id='m_200',
        suspect_xyz=(4.5, -1.2, 0.0),
        max_temp_c=72.0,
        peak_dt_k=52.0,
        rgb_path='/tmp/m_200_before_rgb.jpg',
        thermal_path='/tmp/m_200_before_thermal.jpg',
    )
    assert (ok, verified, payload) == (True, False, None)

    ok2, verified2, _, payload2 = core.handle_capture_verify(
        mode='AFTER_EXCAVATE',
        mission_id='m_200',
        suspect_xyz=(4.5, -1.2, 0.0),
        max_temp_c=285.0,
        peak_dt_k=265.0,
        rgb_path='/tmp/m_200_after_rgb.jpg',
        thermal_path='/tmp/m_200_after_thermal.jpg',
    )
    assert ok2 is True and verified2 is True and payload2 is not None
    assert payload2['mission_id'] == 'm_200'
    assert payload2['stage'] == 'confirmed'
    assert payload2['max_temp_c'] == 285.0
    assert payload2['before_rgb_path'] == '/tmp/m_200_before_rgb.jpg'
    assert payload2['before_thermal_path'] == '/tmp/m_200_before_thermal.jpg'
    assert payload2['rgb_path'] == '/tmp/m_200_after_rgb.jpg'
    assert payload2['thermal_path'] == '/tmp/m_200_after_thermal.jpg'


def test_capture_verify_two_stage_dig_preserves_before_snapshots():
    """1차 굴착 후 온도 상승+미노출(verified=False) 시 before 스냅샷을 유지해 2차 확정 때 묶어 발행."""
    core = SpecAdapterCore(default_stage='suspect', expose_confirm_temp_c=180.0, expose_confirm_dt_k=120.0)
    core.on_mission_state({'mission_id': 'm_201', 'state': 'APPROACH'})

    core.handle_capture_verify(
        mode='BEFORE_EXCAVATE',
        mission_id='m_201',
        suspect_xyz=(3.0, 1.0, 0.0),
        max_temp_c=70.0,
        peak_dt_k=50.0,
        rgb_path='/tmp/b_rgb.jpg',
        thermal_path='/tmp/b_th.jpg',
    )

    # 1차 얕은 쓸기 후: 70 -> 80°C (미션 매니저가 +10°C >= 5°C로 RETRY_DEEPER 판단할 구간)
    ok1, ver1, msg1, pay1 = core.handle_capture_verify(
        mode='AFTER_EXCAVATE',
        mission_id='m_201',
        suspect_xyz=(3.0, 1.0, 0.0),
        max_temp_c=80.0,
        peak_dt_k=60.0,
        rgb_path='/tmp/a1_rgb.jpg',
        thermal_path='/tmp/a1_th.jpg',
    )
    assert ok1 is True and ver1 is False and pay1 is None
    assert '+10.0C' in msg1

    # 2차 깊은 파기 후: 295°C 노출 확정 → 최초 before 스냅샷 + 2차 after 스냅샷 결합
    ok2, ver2, _, pay2 = core.handle_capture_verify(
        mode='AFTER_EXCAVATE',
        mission_id='m_201',
        suspect_xyz=(3.0, 1.0, 0.0),
        max_temp_c=295.0,
        peak_dt_k=275.0,
        rgb_path='/tmp/a2_rgb.jpg',
        thermal_path='/tmp/a2_th.jpg',
    )
    assert ok2 is True and ver2 is True and pay2 is not None
    assert pay2['before_rgb_path'] == '/tmp/b_rgb.jpg'
    assert pay2['before_thermal_path'] == '/tmp/b_th.jpg'
    assert pay2['rgb_path'] == '/tmp/a2_rgb.jpg'
    assert pay2['thermal_path'] == '/tmp/a2_th.jpg'

    # 잘못된 mode 거부
    ok_bad, ver_bad, _, pay_bad = core.handle_capture_verify(
        mode='INVALID',
        mission_id='m_201',
        suspect_xyz=(3.0, 1.0, 0.0),
        max_temp_c=50.0,
        peak_dt_k=30.0,
        rgb_path='',
        thermal_path='',
    )
    assert (ok_bad, ver_bad, pay_bad) == (False, False, None)


def test_capture_verify_rejects_stale_frame_and_frame_max():
    """동일/오래된 프레임 재사용 및 frame_max 폴백 확정을 차단하는지 검증."""
    core = SpecAdapterCore(default_stage='suspect', expose_confirm_temp_c=180.0)
    core.on_mission_state({'mission_id': 'm_202', 'state': 'APPROACH'})

    # frame_max는 BEFORE/AFTER 모두 거부
    ok_fm, ver_fm, _, pay_fm = core.handle_capture_verify(
        mode='AFTER_EXCAVATE',
        mission_id='m_202',
        suspect_xyz=(2.0, 0.0, 0.0),
        max_temp_c=310.0,
        peak_dt_k=290.0,
        rgb_path='/tmp/a_rgb.jpg',
        thermal_path='/tmp/a_th.jpg',
        frame_stamp=10.0,
        measurement_method='frame_max',
    )
    assert (ok_fm, ver_fm, pay_fm) == (False, False, None)

    # BEFORE 저장 (frame_stamp=100.0)
    ok_b, _, _, _ = core.handle_capture_verify(
        mode='BEFORE_EXCAVATE',
        mission_id='m_202',
        suspect_xyz=(2.0, 0.0, 0.0),
        max_temp_c=70.0,
        peak_dt_k=50.0,
        rgb_path='/tmp/b_rgb.jpg',
        thermal_path='/tmp/b_th.jpg',
        frame_stamp=100.0,
        measurement_method='projected',
    )
    assert ok_b is True

    # AFTER에 동일 타임스탬프(100.0) → stale 거부
    ok_stale, ver_stale, msg_stale, pay_stale = core.handle_capture_verify(
        mode='AFTER_EXCAVATE',
        mission_id='m_202',
        suspect_xyz=(2.0, 0.0, 0.0),
        max_temp_c=70.0,
        peak_dt_k=50.0,
        rgb_path='/tmp/a_rgb.jpg',
        thermal_path='/tmp/a_th.jpg',
        frame_stamp=100.0,
        measurement_method='projected',
    )
    assert (ok_stale, ver_stale, pay_stale) == (False, False, None)
    assert msg_stale.startswith('SAME_FRAME: ')

    # 새 프레임(105.0) 도착 시 정상 확정 허용
    ok_new, ver_new, _, pay_new = core.handle_capture_verify(
        mode='AFTER_EXCAVATE',
        mission_id='m_202',
        suspect_xyz=(2.0, 0.0, 0.0),
        max_temp_c=290.0,
        peak_dt_k=270.0,
        rgb_path='/tmp/a2_rgb.jpg',
        thermal_path='/tmp/a2_th.jpg',
        frame_stamp=105.0,
        measurement_method='projected',
    )
    assert ok_new is True and ver_new is True and pay_new is not None


def _thermal_item(id, x, peak_c, dt_k):
    return {'id': id, 'state': 'suspect', 'position': [x, 0.0, 0.0], 'hits': 5,
            'max_dt_k': dt_k, 'last_peak_c': peak_c, 'source': 'thermal', 'algorithm': 'threshold'}


def test_auto_stage_buried_ember_is_suspect_and_exposed_is_confirmed():
    """기본(auto): 지중 잔불(55~95°C)은 suspect(굴착 대상), 노출 잔불(220~380°C)은 confirmed."""
    core = SpecAdapterCore()
    assert core.default_stage == 'auto'
    core.on_mission_state({'mission_id': 'm_1', 'state': 'PATROL'})
    batch = {'suspects': [
        _thermal_item(1, 2.0, peak_c=75.0, dt_k=55.0),     # buried_ember_zone 표면
        _thermal_item(2, 6.0, peak_c=290.0, dt_k=270.0),   # exposed_ember
    ]}
    stages = {x['id']: x['stage'] for x in core.collect_new_suspects(batch)}
    assert stages == {1: 'suspect', 2: 'confirmed'}


def test_auto_stage_threshold_matches_capture_verify_criteria():
    core = SpecAdapterCore(expose_confirm_temp_c=180.0, expose_confirm_dt_k=120.0)
    assert core._stage('thermal', 179.9, 119.9) == 'suspect'
    assert core._stage('thermal', 180.0, 0.0) == 'confirmed'
    assert core._stage('thermal', 100.0, 120.0) == 'confirmed'
    assert core._stage('smoke', 300.0, 280.0) == 'suspect'


def test_forced_stage_modes_still_supported():
    assert SpecAdapterCore(default_stage='confirmed')._stage('thermal', 60.0, 40.0) == 'confirmed'
    assert SpecAdapterCore(default_stage='suspect')._stage('thermal', 300.0, 280.0) == 'suspect'
    assert SpecAdapterCore(default_stage='bogus').default_stage == 'auto'


def test_buried_suspect_reported_again_as_confirmed_after_excavation():
    """굴착 전 suspect 로 보고된 지점이 노출 후 같은 위치에서 confirmed 로 승격 보고될 수 있다."""
    core = SpecAdapterCore()
    core.on_mission_state({'mission_id': 'm_1', 'state': 'PATROL'})
    first = core.collect_new_suspects({'suspects': [_thermal_item(1, 2.0, 75.0, 55.0)]})
    assert first[0]['stage'] == 'suspect'
    core.mark_reported(first[0])
    assert core.collect_new_suspects({'suspects': [_thermal_item(1, 2.0, 80.0, 60.0)]}) == []
    hot = core.collect_new_suspects({'suspects': [_thermal_item(1, 2.0, 300.0, 280.0)]})
    assert hot[0]['stage'] == 'confirmed'


def _patrol(**kw):
    core = SpecAdapterCore(**kw)
    core.on_mission_state({'mission_id': 'm_1', 'state': 'PATROL'})
    return core


def _report(core, item):
    fresh = core.collect_new_suspects({'suspects': [item]})
    for f in fresh:
        core.mark_reported(f)
    return [(f['id'], f['stage']) for f in fresh]


def test_suspect_next_to_a_reported_confirmed_is_not_reported():
    """백엔드(#33)는 confirmed 0.8 m 안에 온 suspect 를 그 열원에 흡수해 기록·방송하지 않는다.
    보내면 미션은 이미 확정된 자리 옆을 다시 파러 가므로 같은 기준으로 보내지 않는다."""
    core = _patrol()
    assert _report(core, _thermal_item(1, 2.0, 290.0, 270.0)) == [(1, 'confirmed')]
    near = _thermal_item(2, 2.7, 75.0, 55.0)
    assert _report(core, near) == []
    assert core.is_duplicate({**near, 'x': 2.7, 'y': 0.0, 'z': 0.0, 'stage': 'suspect'})
    assert _report(core, _thermal_item(3, 2.9, 75.0, 55.0)) == [(3, 'suspect')]


def test_confirmed_next_to_a_reported_suspect_is_still_reported():
    """반대로 suspect 옆의 confirmed 는 보내야 백엔드가 그 suspect 를 승격한다."""
    core = _patrol()
    assert _report(core, _thermal_item(1, 2.0, 75.0, 55.0)) == [(1, 'suspect')]
    assert _report(core, _thermal_item(2, 2.6, 290.0, 270.0)) == [(2, 'confirmed')]


def test_duplicates_use_horizontal_distance_like_the_db():
    """DB 는 x, y 만으로 같은 지점을 찾는다. 높이만 다른 지점은 같은 지점이다."""
    core = _patrol()
    _report(core, _thermal_item(1, 2.0, 75.0, 55.0))
    item = _thermal_item(2, 2.3, 75.0, 55.0)
    item['position'][2] = 0.45                       # 3D 0.54 m, 수평 0.3 m
    assert _report(core, item) == []


def test_confirmed_absorb_radius_can_be_turned_off():
    core = _patrol(confirmed_merge_radius_m=0.0)
    _report(core, _thermal_item(1, 2.0, 290.0, 270.0))
    assert _report(core, _thermal_item(2, 2.7, 75.0, 55.0)) == [(2, 'suspect')]
