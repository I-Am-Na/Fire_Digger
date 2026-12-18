"""PC A 3차 Standalone에서 Smooth_Trees, Phase 5 보행, 굴착과 물 분사를 준비한다.
기존 브리지의 /cmd_vel, /excavate/arm_command, /spray/command와 센서 그래프를 사용한다.
V3에서 Tree_06·07과 Ember_02·연기를 끄고 PC A 열화상에서도 Ember_02를 제외한다.
--check로 소화 키트와 Flow 프리셋, 잔불 복원을 앱 기동 전에 시험할 수 있다.
"""
import asyncio
import builtins
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import sys
import threading
import time
import urllib.error
import urllib.request

SIM = Path(__file__).resolve().parent
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import run_standalone as base

KIT = SIM / "rl/.assets/suppression"
MAPS = Path.home() / ".cache/Fire_Digger/standalone_v3/maps"


DISABLED_PATHS = (
    "/World/PostFireWorld/Trees/Tree_06",
    "/World/PostFireWorld/Trees/Tree_07",
    "/World/PostFireWorld/Embers/Ember_02",
    "/World/PostFireSmoke/Ember_02",
)
ACTIVE_EMBERS = {f"Ember_{i:02d}" for i in range(8) if i != 2}


def v3_heat_sources():
    """SkyThermal 초기화 후 이 실행의 열원만 ID로 선별한다. 원본 좌표 파일은 유지한다."""
    entries = json.loads(base.SCENE.with_name("embers_gt.json").read_text(encoding="utf-8"))["embers"]
    active = [e for e in entries if e["id"] in ACTIVE_EMBERS]
    if len(active) != len(ACTIVE_EMBERS) or {e["id"] for e in active} != ACTIVE_EMBERS:
        raise RuntimeError("V3 열원 좌표 누락 또는 중복 · embers_gt.json 확인 필요")
    return [{"label": e["label"], "position": [float(e[k]) for k in "xyz"]} for e in active]


def attach_v3_scene(stage):
    from pxr import Usd

    base.attach_scene(stage)
    # 원본 USD에 저장하지 않고 탑뷰·물리·센서에 동일한 장면을 제공한다.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path in DISABLED_PATHS:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.SetActive(False) or prim.IsActive():
                raise RuntimeError(f"V3 비활성화 실패 · {path}")
    print("[V3] 비활성화 완료 · Tree_06·07 (충돌체 포함), Ember_02 잔불·연기")


def checked_embers(field):
    embers = field.embers()
    names = {name for name, _, _ in embers}
    if names != ACTIVE_EMBERS:
        raise RuntimeError(f"V3 분사 대상 불일치 · 감지 {sorted(names)}")
    return embers


def preflight(args):
    base.preflight(args)
    if os.getenv("FIRE_DIGGER_SUPPRESSION_KIT") == "0":
        raise SystemExit("V3에는 소화 키트가 필요합니다. FIRE_DIGGER_SUPPRESSION_KIT=0 설정을 해제하세요.")
    # water_spray.WaterSpray가 실제로 검색하는 설치 경로와 일치시킨다.
    presets = sorted(Path.home().glob("isaacsim/extscache/omni.flowusd-*/data/presets/Fire/Fire.usda"))
    if not presets:
        raise SystemExit("Flow 분사 프리셋 누락 · ~/isaacsim/extscache/omni.flowusd-*/data/presets/Fire/Fire.usda")
    required = (KIT / "suppression_rig.py", KIT / "suppression_kit.usda",
                SIM / "spray_controller.py", SIM / "water_spray.py", presets[-1])
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise SystemExit(f"V3 필수 파일 누락 · {path}")
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
        if args.debug:
            print(f"[V3] {path}")
    if '"spray_tip"' not in (KIT / "suppression_kit.usda").read_text():
        raise SystemExit("소화 키트에 spray_tip 노즐이 없습니다.")
    return presets[-1]


def check_assets(preset):
    """임시 메모리 장면에서만 키트와 잔불을 조작한다."""
    import numpy as np
    from pxr import Sdf, Usd, UsdGeom, UsdUtils

    _, _, missing = UsdUtils.ComputeAllDependencies(str(KIT / "suppression_kit.usda"))
    if missing:
        raise RuntimeError(f"소화 키트 참조 누락 · {missing}")
    stage = Usd.Stage.CreateInMemory()
    attach_v3_scene(stage)
    layer = Sdf.Layer.FindOrOpen(str(preset))
    if not layer or not layer.GetPrimAtPath("/Fire/flowEmitterSphere"):
        raise RuntimeError(f"Flow 방출구 누락 · {preset}")
    if not Sdf.CopySpec(layer, "/Fire", stage.GetSessionLayer(), "/World/WaterSpray"):
        raise RuntimeError("Flow 프리셋 복사 실패")
    spot = stage.DefinePrim("/World/Spot")
    spot.GetReferences().AddReference(str(SIM / "rl/.assets/spot_stowed.usda"), "/spot")
    rig = base.load_module(KIT / "suppression_rig.py").attach(stage, "/World/Spot/body")
    for _ in range(10):
        rig.update(0.02)
    points = np.asarray(rig.mesh.GetPointsAttr().Get())
    if not points.size or not np.isfinite(points).all():
        raise RuntimeError("호스 좌표 오류")
    if not stage.GetPrimAtPath("/World/Spot/body/arm0_link_wr1/suppression_nozzle/spray_tip"):
        raise RuntimeError("손목에 분사 노즐이 연결되지 않았습니다.")
    field = base.load_module(SIM / "spray_controller.py").EmberField(stage)
    embers = checked_embers(field)
    sources = v3_heat_sources()
    print(f"[V3] PC A 열원 좌표 검사 완료 · Ember_02 제외 · {len(sources)}개")
    for name, _, _ in embers:
        image = UsdGeom.Imageable(stage.GetPrimAtPath("/World/PostFireWorld/Embers/" + name))
        before = image.ComputeVisibility()
        field.extinguish(name)
        if image.ComputeVisibility() != UsdGeom.Tokens.invisible:
            raise RuntimeError(f"{name} 진압 표시 실패")
        field.restore()
        if image.ComputeVisibility() != before:
            raise RuntimeError(f"{name} 복원 실패")
    print(f"[V3] 사전 검사 통과 · 노즐·호스 {len(points)}점 · Flow · 잔불 {len(embers)}개 숨김/복원")


def upload_map(url, image, meta, stop):
    """동일한 캡처를 재사용한다. 웹 오류가 발생해도 Kit의 렌더링을 계속한다."""
    boundary = "----FireDiggerStandaloneV3"
    parts = []
    for key in ("width_px", "height_px", "resolution", "origin_x", "origin_y"):
        parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n'
                      f'{meta[key]}\r\n').encode())
    parts.extend([(f'--{boundary}\r\nContent-Disposition: form-data; name="image_file"; '
                   'filename="topview_map.png"\r\nContent-Type: image/png\r\n\r\n').encode(),
                  image, f"\r\n--{boundary}--\r\n".encode()])
    request = urllib.request.Request(url, data=b"".join(parts), method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    delay = 2
    while not stop.is_set():
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                print(f"[V3] 지도 업로드 성공 ({response.status}) · {url}", flush=True)
                return
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code < 500 and exc.code not in (408, 429):
                print(f"[V3] 지도 업로드 중단 · HTTP {exc.code} · {url}", flush=True)
                return
            reason = str(exc)
        except OSError as exc:
            reason = str(exc)
        print(f"[V3] 지도 전송 실패 · {reason} · {delay}초 후 재시도", flush=True)
        if stop.wait(delay):
            return
        delay = min(delay * 2, 30)


async def capture_map(stack, args):
    exporter = base.load_module(SIM / "export_topview_map.py", TOPVIEW_EMBEDDED=True)
    exporter.OUT_DIR = MAPS
    png = MAPS / "topview_map.png"
    previous = png.stat().st_mtime_ns if png.exists() else None
    await exporter.run(upload=False)
    if not png.exists() or png.stat().st_mtime_ns == previous:
        raise RuntimeError("새 탑뷰 PNG 생성 실패")
    if args.no_upload or not exporter.WEB_API_URL:
        print(f"[V3] 지도 로컬 저장 · {png}")
        return
    url = exporter.WEB_API_URL.rstrip("/") + "/api/map"
    meta = json.loads((MAPS / exporter.META_NAME).read_text())
    stop = threading.Event()
    worker = threading.Thread(target=upload_map, name="v3-map", daemon=True,
                              args=(url, png.read_bytes(), meta, stop))
    worker.start()
    stack.callback(worker.join, 5.5)
    stack.callback(stop.set)


def create_drive():
    import omni.timeline
    from isaacsim.core.simulation_manager import SimulationManager

    bridge = base.load_module(SIM / "spot_arm_excavate_bridge.py")
    bridge.ISAAC_SIM_DIR_CANDIDATES = (SIM,)
    bridge.SUPPRESSION_RIG_CANDIDATES = (KIT / "suppression_rig.py",)
    bridge.RL_STOWED_USD_CANDIDATES = (str(SIM / "rl/.assets/spot_stowed.usda"),)

    class V3Drive(bridge.SpotArmExcavateBridge):
        waiting_since = None

        async def setup(self):
            # Kit가 이미 update 중이다. World 생성자의 동기 render 대신 브리지의
            # initialize_simulation_context_async 경로로 한 번만 물리 환경을 만든다.
            previous = builtins.ISAAC_LAUNCHED_FROM_TERMINAL
            try:
                builtins.ISAAC_LAUNCHED_FROM_TERMINAL = True
                await super().setup()
            finally:
                builtins.ISAAC_LAUNCHED_FROM_TERMINAL = previous
            self.check_spray()

        def check_spray(self):
            ctl = self.spray_ctl
            if self.hose_rig is None or ctl is None or ctl.aim is None or ctl.spray is None:
                raise RuntimeError("V3 분사 준비 실패 · 앞선 소화 킷 부착 및 Flow 로그를 확인하세요.")
            if not ctl.spray.emitters or not all(p.IsValid() for p in ctl.spray.emitters):
                raise RuntimeError("분사 방출구 연결 실패")
            embers = checked_embers(ctl.field)
            print(f"[V3] 분사 준비 완료 · 소화 킷·노즐·Flow·잔불 {len(embers)}개 확인")

        def _on_physics_step(self, step_size):
            if self.init_failed:
                return
            if not self.ready and SimulationManager.get_physics_sim_view() is None:
                if self.waiting_since is None:
                    self.waiting_since = time.monotonic()
                elif time.monotonic() - self.waiting_since > 10:
                    self.init_failed = True
                    print("[V3] 물리 뷰 준비 시간 초과 · Stop 후 Play가 필요합니다.")
                    omni.timeline.get_timeline_interface().pause()
                return
            self.waiting_since = None
            super()._on_physics_step(step_size)

        def _on_stop(self, event):
            self.waiting_since = None
            ctl = self.spray_ctl
            had_hits = bool(ctl and ctl.field.off)
            # 접힌 자세에서 정지했어도 다음 호스 갱신을 강제한다.
            self._hose_arm = None
            super()._on_stop(event)
            if ctl is None:
                return
            if (ctl.active or ctl.field.off or ctl.spray is None or ctl.spray.on
                    or any(p.GetAttribute("enabled").Get() for p in ctl.spray.emitters)
                    or self.arm_state != "STOWED" or self.hose_rig is None
                    or self.litter_rake is None
                    or any(pile.exposed for pile in self.litter_rake.piles)):
                self.init_failed = True
                print("[V3] Stop 복원 실패 · 기립 차단, 소화 키트와 낙엽 상태 확인 필요")
                return
            print("[V3] Stop · PC A 분사 정지, 팔·호스·낙엽·잔불 초기화 완료")
            if had_hits:
                print("[V3] 동일 잔불 재시험 전 PC B thermal_sim_node를 재시작해 진압 좌표를 초기화하세요.")

    return V3Drive(base.WORLD, (0.0, 0.0))


async def setup_views(app, stack, load, thermal):
    import carb.settings
    import omni.ui as ui
    from omni.kit.viewport.utility import create_viewport_window, get_active_viewport_window
    from omni.kit.viewport.window import get_viewport_window_instances

    windows = sorted((w for w in get_viewport_window_instances() if w.visible), key=lambda w: w.title)
    first = windows[0] if windows else get_active_viewport_window()
    if not first:
        raise RuntimeError("기본 뷰포트를 찾지 못했습니다.")
    if len(windows) > 1:
        second = windows[1]
    else:
        second = create_viewport_window("Viewport 2", width=800, height=540)
        if not second:
            raise RuntimeError("두 번째 뷰포트 생성 실패")
        stack.callback(second.destroy)
    await app.next_update_async()

    async def dock(window, position, ratio):
        for _ in range(10):
            target = ui.Workspace.get_window(first.title)
            handle = ui.Workspace.get_window(window.title)
            if target and handle:
                handle.dock_in(target, position, ratio)
                await app.next_update_async()
                return
            await app.next_update_async()
        raise RuntimeError(f"도킹할 창을 찾지 못했습니다 · {window.title}")

    if thermal:
        await dock(thermal.window, ui.DockPosition.BOTTOM, 0.34)
    await dock(second, ui.DockPosition.RIGHT, 0.5)

    settings = carb.settings.get_settings()
    for window in (first, second):
        key = f"/persistent/app/viewport/{window.viewport_api.id}/guide/grid/visible"
        previous = settings.get(key)
        if previous is None:
            stack.callback(settings.destroy_item, key)
        else:
            stack.callback(settings.set, key, previous)
        settings.set_bool(key, False)
    load(base.RUNTIME / "spot_follow_camera.py")
    follow = builtins._fire_digger_follow_camera
    stack.callback(follow.cleanup)
    await app.next_update_async()
    if (str(first.viewport_api.camera_path), str(second.viewport_api.camera_path)) != (follow.CHASE, follow.TOP):
        raise RuntimeError("후방·상공 카메라 배정을 확인하세요.")


async def prepare(args, stack):
    import carb.settings
    import omni.kit.app
    import omni.timeline
    import omni.usd

    app = omni.kit.app.get_app()
    context = omni.usd.get_context()
    timeline = omni.timeline.get_timeline_interface()
    manager = app.get_extension_manager()

    def load(path, **options):
        if args.debug:
            print(f"[PC A] {path}")
        return runpy.run_path(str(path), init_globals=options)

    print("[PC A] 1/5 맵과 ROS 2 브리지 준비")
    for ext in ("omni.usd.schema.flow", "omni.flowusd", "isaacsim.ros2.bridge"):
        if not manager.is_extension_enabled(ext):
            manager.set_extension_enabled_immediate(ext, True)
            await app.next_update_async()
        if not manager.is_extension_enabled(ext):
            raise RuntimeError(f"확장 활성화 실패 {ext}")
    import rclpy

    for key in ("enabled", "rayTracedTranslucencyEnabled", "rayTracedReflectionsEnabled", "pathTracingEnabled"):
        carb.settings.get_settings().set_bool("/rtx/flow/" + key, True)
    stage = context.get_stage()
    attach_v3_scene(stage)
    for _ in range(5):
        await app.next_update_async()
    while context.get_stage_loading_status()[2]:
        await app.next_update_async()

    print("[PC A] 2/5 로봇 배치 전 탑뷰 촬영", "로컬 저장" if args.no_upload else "웹 업로드 시도")
    await capture_map(stack, args)
    if not timeline.is_stopped():
        timeline.stop()
        await app.next_update_async()
    if context.get_stage() != stage:
        raise RuntimeError("초기화 중 장면이 변경됐습니다.")

    print("[PC A] 3/5 Spot·팔·갈퀴·소화 키트·Phase 5 준비")
    drive = create_drive()
    stack.callback(lambda: rclpy.shutdown() if rclpy.ok() else None)
    stack.callback(drive.cleanup)
    builtins._fire_digger_arm_bridge = drive
    stack.callback(delattr, builtins, "_fire_digger_arm_bridge")
    await drive.setup()
    if not drive.litter_rake or len(drive.litter_rake.piles) != 2:
        raise RuntimeError("낙엽 더미 연결 실패")

    print("[PC A] 4/5 전면 카메라·사방 Depth·odom·TF 준비")
    load(base.RUNTIME / "setup_sensor_graph.py")
    stack.callback(builtins._fire_digger_odom_sub.unsubscribe)
    load(base.RUNTIME / "spot_avoid_sensors.py")
    for path in ("/World/Spot/body/camera_link/Camera", "/World/ROS_SensorGraph", "/World/ROS_AvoidDepthGraph"):
        if not stage.GetPrimAtPath(path):
            raise RuntimeError(f"센서 연결 실패 {path}")
    await app.next_update_async()

    print("[PC A] 5/5 관찰 화면 준비")
    if not args.headless:
        thermal = None
        if not args.no_thermal:
            load(SIM / "spot_thermal_view.py", LITTER_FOLDER=base.SCENE.parent)
            thermal = builtins._fire_digger_thermal_view
            if not thermal:
                raise RuntimeError("Thermal View 연결 실패")
            stack.callback(thermal.cleanup)
            # 첫 프레임을 처리하기 전에 V3 뷰어의 열 확산 입력만 교체한다.
            thermal.pipeline.sources = v3_heat_sources()
            print(f"[V3] PC A 열화상 · Ember_02 제외 · 열원 {len(thermal.pipeline.sources)}개")
        await setup_views(app, stack, load, thermal)
    stack.callback(timeline.stop)
    if args.no_play:
        print("[PC A] 준비 완료 · 수동 Play 대기")
        return
    timeline.play()
    deadline = time.monotonic() + 30
    while not drive.ready or drive._spray_sub is None:
        await app.next_update_async()
        if drive.init_failed:
            raise RuntimeError("Spot 기립 초기화 실패")
        if time.monotonic() > deadline:
            raise RuntimeError("기립 또는 /spray/command 구독 대기 30초 초과")
    print("[V3] Spot 기립 및 분사 구독 완료 · PC B 명령 대기")


async def startup(args, stack):
    await asyncio.wait_for(prepare(args, stack), timeout=300)


def run(sim, args):
    # 시작 도중 창을 닫거나 Ctrl+C를 눌러도 V3가 만든 코루틴부터 정리한다.
    with ExitStack() as stack:
        task = sim.run_coroutine(startup(args, stack), run_until_complete=False)
        try:
            while sim.is_running() and not task.done():
                sim.update()
            if task.done():
                task.result()
                while sim.is_running():
                    sim.update()
        finally:
            if not task.done():
                task.cancel()
                for _ in range(10):
                    if task.done() or not sim.is_running():
                        break
                    sim.update()


def main():
    args = base.parse_args()
    preset = preflight(args)
    if args.check:
        check_assets(preset)
        return
    if not args.headless and not os.getenv("DISPLAY"):
        raise SystemExit("GUI 디스플레이가 없습니다. --headless 옵션을 사용하세요.")
    sys.argv = sys.argv[:1]
    checkpoint = Path(os.getenv("FIRE_DIGGER_RL_CKPT") or base.CHECKPOINT)
    os.environ["FIRE_DIGGER_RL_CKPT"] = str(checkpoint.expanduser().resolve())
    from isaacsim import SimulationApp

    sim = SimulationApp({"headless": args.headless, "fast_shutdown": False,
                         "window_width": 1920, "window_height": 1080, "multi_gpu": False})
    try:
        run(sim, args)
    except KeyboardInterrupt:
        print("[V3] 종료 요청")
    finally:
        try:
            # 뷰포트와 구독 해제에 따른 Kit 이벤트를 처리한 뒤 앱을 닫는다.
            for _ in range(3):
                if not sim.is_running():
                    break
                sim.update()
        finally:
            sim.close()


if __name__ == "__main__":
    main()
