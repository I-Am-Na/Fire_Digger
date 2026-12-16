"""초기 뷰포트 렌더링을 기다린 뒤 선택한 Smooth 버전의 /World만 세션에 참조한다.
저장된 색상과 조명은 재사용하고 /Render를 제외한 뒤 촬영 도구의 pilot Flow 설정을 사용한다.
촬영과 같은 110프레임 예열과 바람을 세션 레이어에만 적용한다.
heat는 열 분포 지도, sky와 litter는 상공 진단, litter-spot·litter-arm은 보행·굴착, litter-demo는 단독 자동 굴착을 연결한다.
두 Spot 모드는 탑뷰 지도를 먼저 저장하고, 센서와 분리한 SpotFrontView 및 전면 RGB·시맨틱·열원·연기 탐지 창도 연다.
"""
import asyncio
import builtins
import json
import math
import os
import runpy
from pathlib import Path

import omni.kit.app
import omni.timeline
import omni.ui as ui
import omni.usd
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf, Sdf, Usd, UsdGeom


async def ready_viewport(app, context):
    while True:
        await app.next_update_async()
        viewport = get_active_viewport()
        stage = context.get_stage()
        if stage and viewport and not context.get_stage_loading_status()[2]:
            stage_id = context.get_stage_id()
            await viewport.wait_for_rendered_frames(3)
            if context.get_stage_id() == stage_id and not context.get_stage_loading_status()[2]:
                return stage_id, stage, viewport


def attach_world(stage, path):
    # 최초 빈 장면을 닫으면 Hydra가 만드는 기본 카메라와 장면 교체가 겹칠 수 있다.
    # /Render 아래의 저장된 뷰포트와 현재 Kit의 뷰포트가 같은 경로를 사용한다.
    if not stage.GetRootLayer().anonymous or any(
        stage.GetPrimAtPath("/World/" + name) for name in ("PostFireWorld", "PostFireSmoke", "Check")
    ):
        raise RuntimeError("기존 장면 보호를 위해 새 Isaac Sim 창에서만 맵을 연결합니다.")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        world = stage.OverridePrim("/World")
        if not world.GetReferences().AddReference(path, "/World"):
            raise RuntimeError(f"Smooth 참조 실패: {path}")
    for name in ("PostFireWorld/Terrain", "PostFireSmoke", "Check/Cameras/Ember_01"):
        if not stage.GetPrimAtPath("/World/" + name):
            raise RuntimeError(f"Smooth 구성 누락: {name}")


def capture_velocity(phase, wind):
    # capture_smoke_dataset.py의 예열·촬영 반복문과 같은 식.
    wx, wy, wz = wind
    return Gf.Vec3f(wx + 0.55 * math.sin(phase * 0.16),
                    wy + 0.45 * math.cos(phase * 0.13), 1.20 + wz)


async def export_topview(app, context, stage_id):
    """자동 실행 시 공유 지도 갱신은 사용자가 업로드를 켠 경우에만 수행한다."""
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_stopped():
        print("[topview] Stop 상태가 아니므로 자동 촬영 생략")
        return
    script = Path(os.environ["FIRE_DIGGER_RUNTIME"]).parent / "export_topview_map.py"
    try:
        exporter = runpy.run_path(str(script), init_globals={"TOPVIEW_EMBEDDED": True})
        upload = os.environ.get("FIRE_DIGGER_UPLOAD_MAP") == "1"
        await asyncio.wait_for(exporter["run"](upload=upload), timeout=60)
    except Exception:
        import traceback
        print("[topview] 자동 내보내기 실패 · Spot 설정 계속")
        traceback.print_exc()
    finally:
        # Replicator가 촬영 후 Pause로 남으면 굴착 브리지의 Stop 조건을 복구한다.
        if context.get_stage_id() == stage_id and not timeline.is_stopped():
            timeline.stop()
            await app.next_update_async()


async def open_scene():
    path = os.environ["FIRE_DIGGER_EFFECT_SCENE"]
    capture = runpy.run_path(os.environ["FIRE_DIGGER_CAPTURE"])
    pilot = capture["_build_clip_specs"]("pilot")[0]
    app = omni.kit.app.get_app()
    context = omni.usd.get_context()
    print("[Smooth] 기본 뷰포트 렌더링 대기")
    stage_id, stage, viewport = await asyncio.wait_for(ready_viewport(app, context), 90)
    print("[Smooth] 기본 뷰포트 준비 완료 · /World 연결")
    attach_world(stage, path)
    version = os.environ.get("FIRE_DIGGER_SMOOTH_VERSION", "v1")
    print(f"[Smooth] {version} · {path}")
    if version == "visual-v2":
        # 저장된 시각 레이어의 지형·정답·비전 설정은 원본을 공유한다.
        path = str(Path(path).parents[1] / "postfire_world_refined_smooth/effects_litter/Smooth_Embers.usda")
    if Path(path).parent.name == "effects_litter":
        runtime = Path(path).parents[2] / "runtime"
        if version != "visual-v2":
            match_capture = version == "v2-low" and os.environ.get("FIRE_DIGGER_SMOKE_LIGHTING", "1") == "1"
            lighting = runpy.run_path(str(runtime / "litter_lighting.py"))
            lighting["apply_lighting"](
                stage, path, enabled=os.environ.get("FIRE_DIGGER_DARK_BACKGROUND", "1") == "1",
                capture_sun=pilot["sun"] if match_capture else None,
            )
        litter_tools = runpy.run_path(str(runtime / "litter_rake.py"))
        if os.environ.get("FIRE_DIGGER_FULL_LEAVES") == "1":
            # PC B 전달본의 250장 레이어만 이번 세션에서 제외해 원본 밀도를 복원한다.
            leaves = Path(path).with_name("Leaves_250.usdc")
            if leaves.is_file():
                stage.MuteLayer(str(leaves.resolve()))
        else:
            litter_tools["thin_leaves"](stage)
        litter_tools["label_temperatures"](stage, Path(path).parent)
        # USD의 온도는 유지하고 이 낙엽 장면의 카메라 매핑에는 클래스만 포함한다.
        from omni.syntheticdata import SyntheticData
        SyntheticData.Get().set_instance_mapping_semantic_filter("class:*")
    await asyncio.wait_for(viewport.wait_for_rendered_frames(3), 90)
    if context.get_stage_id() != stage_id:
        return
    if os.environ.get("FIRE_DIGGER_SPOT_PILE"):
        print("[Smooth] Spot 배치 전 탑뷰 지도 저장 중")
        await export_topview(app, context, stage_id)
        if context.get_stage_id() != stage_id:
            return
    capture["_enable_flow"]()
    for _ in range(5):
        await app.next_update_async()
    if context.get_stage_id() != stage_id:
        return
    litter = os.path.basename(os.path.dirname(path)) == "effects_litter"
    viewport.camera_path = "/World/Check/Cameras/Ember_00" if litter else "/World/Check/Cameras/Ember_01"
    if os.environ.get("FIRE_DIGGER_HEAT_MAP"):
        window = ui.Window("Smooth Thermal | Map", width=445, height=465)
        with window.frame:
            ui.Image(os.environ["FIRE_DIGGER_HEAT_MAP"], fill_policy=ui.FillPolicy.PRESERVE_ASPECT_FIT)
        builtins._fire_digger_heat_map = window

    root = stage.GetPrimAtPath("/World/PostFireSmoke")
    emitters = [p for p in Usd.PrimRange(root) if p.GetTypeName() == "FlowEmitterSphere"]
    expected = 8
    if len(emitters) != expected:
        raise RuntimeError(f"촬영용 연기 방출구 {expected}개를 확인하세요.")
    print(f"[Smooth] {pilot['name']} · 잔불 연기 {expected}개 · 110프레임 예열 시작")
    phase = 0
    while context.get_stage_id() == stage_id and root.IsValid():
        velocity = capture_velocity(phase, pilot["wind"])
        with Usd.EditContext(stage, stage.GetSessionLayer()), Sdf.ChangeBlock():
            for emitter in emitters:
                capture["_set_attr_if_exists"](emitter, "velocity", velocity)
        await app.next_update_async()
        phase += 1
        if phase == 110:
            print(f"[Smooth] 연기 예열 완료 · 잔불 카메라 Ember_00~{expected-1:02d}")
            if context.get_stage_id() == stage_id:
                pile = os.environ.get("FIRE_DIGGER_SPOT_PILE")
                if pile:
                    label = f"낙엽 {pile}"
                    runtime = Path(os.environ["FIRE_DIGGER_RUNTIME"])
                    manager = app.get_extension_manager()
                    bridge = "isaacsim.ros2.bridge"
                    if not manager.is_extension_enabled(bridge):
                        print("[Smooth] 맵 예열 후 ROS 2 브리지 활성화 시작", flush=True)
                        manager.set_extension_enabled_immediate(bridge, True)
                        await app.next_update_async()
                    if not manager.is_extension_enabled(bridge):
                        raise RuntimeError("ROS 2 브리지 활성화 실패")
                    try:
                        import rclpy
                    except ImportError as exc:
                        print(f"[Smooth] rclpy 로드 실패 · Spot 설정 중단: {exc}", flush=True)
                        raise
                    print(f"[Smooth] ROS 2 브리지 준비 완료 · {rclpy.__file__}", flush=True)
                    if context.get_stage_id() != stage_id:
                        return
                    arm = os.environ.get("FIRE_DIGGER_DRIVE") == "litter-arm"
                    # 물리 6스텝마다 렌더링하면 33.3 Hz, 회피 카메라는 3프레임마다 11.1 Hz다.
                    fast = not arm and os.environ.get("FIRE_DIGGER_FAST", "1") == "1"
                    if arm:
                        adapter = runpy.run_path(str(runtime.parent / "spot_arm_excavate_bridge.py"))
                        # 탐지 확인용 출발점. 카메라와 열원 설정은 그대로 두고 몸체만 목표로 돌린다.
                        presets = {
                            "buried": ((-0.0719, -4.9341), "Ember_00", "buried_ember_zone"),
                            "buried2": ((-2.1616, 7.3795), "Ember_01", "buried_ember_zone"),
                            "easy": ((2.6092, -0.4191), "Ember_04", "exposed_ember"),
                        }
                        if pile in presets:
                            spawn, target_id, expected = presets[pile]
                            gt = json.loads(Path(path).with_name("embers_gt.json").read_text())
                            target = next((e for e in gt["embers"] if e["id"] == target_id), None)
                            if not target or target["label"] != expected:
                                raise RuntimeError(f"{target_id} 위치 또는 라벨 확인 필요 ({expected})")
                            kind = "매립" if expected == "buried_ember_zone" else "노출"
                            label = f"{kind} 잔불 {target_id}"
                            dx, dy = target["x"] - spawn[0], target["y"] - spawn[1]
                            yaw_deg = math.degrees(math.atan2(dy, dx))
                            print(f"[Smooth] {label} 정면 {math.hypot(dx, dy):.2f} m · 스폰 {spawn} · yaw {yaw_deg:.2f}°")
                        else:
                            # 기존 평지 정책은 경사가 완만한 지점에서 선택한 낙엽 방향으로 시작한다. Phase 5도 같은 위치를 쓴다.
                            spawn, yaw_deg = {"1": ((5.60, -2.575), -134.85),
                                              "2": ((-7.275, 4.375), 52.01)}[pile]
                        drive = adapter["SpotArmExcavateBridge"](
                            Path(path).parent.parent, spawn, spawn_yaw=math.radians(yaw_deg))
                        drive.litter_rake = litter_tools["LitterRake"](stage, Path(path).parent, drive.surface)
                        if os.environ.get("FIRE_DIGGER_LOCAL_DIG") == "1":
                            demo = runpy.run_path(str(runtime / "litter_demo.py"))
                            drive.local_demo = demo["LitterDemo"](target)
                        await drive.setup()
                        builtins._fire_digger_arm_bridge = drive
                    else:
                        adapter = runpy.run_path(str(runtime / "spot_phase5_drive.py"),
                                                 init_globals={"PHASE5_RENDER_STEPS": 6 if fast else 4})
                        # 학습 보행은 양쪽 모두 +X 방향. 첫 더미 서쪽의 Rock_03을 피한다.
                        spawn = {"1": (-1.85, -7.60), "2": (-7.55, 7.61)}[pile]
                        drive = await adapter["start"](spawn)
                    if context.get_stage_id() != stage_id:
                        drive.cleanup()
                        return
                    sensor_options = {"RENDER_HZ": 200 / 6} if fast else {}
                    if fast:
                        viewport.set_texture_resolution((640, 480))
                        print("[Smooth] Phase 5 경량 모드 · 뷰포트 640×480 · 렌더 목표 33.3 Hz")
                    sensors = runpy.run_path(str(runtime / "setup_sensor_graph.py"))
                    body = sensors["_find_spot_body"](stage)
                    if not body or not stage.GetPrimAtPath(f"{body.GetPath()}/camera_link/Camera"):
                        raise RuntimeError("Spot 전면 카메라 연결 실패")
                    runpy.run_path(str(runtime / "spot_avoid_sensors.py"), init_globals=sensor_options)
                    if not stage.GetPrimAtPath("/World/ROS_AvoidDepthGraph"):
                        raise RuntimeError("사방 회피 센서 연결 실패")
                    mode = "굴착 브리지" if arm else "Phase 5 보행"
                    print(f"[Smooth] {mode} · 사방 회피 센서 연결 완료")
                    viewport.camera_path = sensors["_spot_view_path"](str(body.GetPath()))
                    try:
                        runpy.run_path(str(runtime.parent / "spot_thermal_view.py"),
                                       init_globals={"LITTER_FOLDER": Path(path).parent})
                    except Exception:
                        import traceback
                        print("[Smooth] 열화상 뷰어 연결 실패 · 센서 그래프와 주행은 유지")
                        traceback.print_exc()
                    action = "단독 자동 굴착" if arm and drive.local_demo else "/cmd_vel 대기"
                    print(f"[Smooth] {label} · Spot 전면 카메라 연결 완료 · 뷰포트 SpotFrontView · Play 후 {action}")
                elif os.environ.get("FIRE_DIGGER_SKY_VIEW"):
                    print("[Smooth] 상공 카메라 연결")
                    try:
                        runpy.run_path(os.environ["FIRE_DIGGER_SKY_VIEW"])
                    except Exception:
                        import traceback
                        traceback.print_exc()


def report_scene_error(task):
    if not task.cancelled() and task.exception() is not None:
        import traceback
        print("[Smooth] 장면 실행 중단", flush=True)
        traceback.print_exception(task.exception())


builtins._fire_digger_smoke_task = asyncio.ensure_future(open_scene())
builtins._fire_digger_smoke_task.add_done_callback(report_scene_error)
