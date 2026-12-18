"""PC A의 Smooth_Trees 원본을 참조하고 Spot·팔·갈퀴와 Phase 5 보행을 연결한다.
기존 탑뷰 업로드, ROS 2 카메라·회피 센서, Thermal View와 두 추적 시점을 순서대로 준비한다.
run_standalone.sh에서 호출하며 PC B의 비전·미션 노드는 실행하지 않는다.
"""
import argparse
import asyncio
import builtins
from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
import runpy
import sys

SIM = Path(__file__).resolve().parent
RUNTIME = SIM / "runtime"
WORLD = SIM / "postfire_world_refined_smooth_v2_low"
SCENE = WORLD / "effects_litter/Smooth_Trees.usda"
VISION = SIM.parent / "ros2_ws/src/ember_vision"
ISAAC = Path(os.environ.get("ISAAC_ROOT", "~/isaacsim")).expanduser().resolve()
CHECKPOINT = SIM / "rl/checkpoints/curriculum_phase5_best.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="PC A 통합 실행 · ROS_DOMAIN_ID=116 · Fast DDS")
    parser.add_argument("--check", action="store_true", help="앱 실행 없이 파일과 환경 확인")
    parser.add_argument("--no-upload", action="store_true", help="탑뷰를 로컬에만 저장")
    parser.add_argument("--no-thermal", action="store_true", help="열화상·YOLO 화면 생략")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-play", action="store_true", help="초기화 후 수동 Play 대기")
    mode.add_argument("--headless", action="store_true", help="뷰포트와 열화상 화면 없이 센서·보행 실행")
    parser.add_argument("--debug", action="store_true", help="설정과 실행 스크립트 경로 출력")
    return parser.parse_args()


def preflight(args):
    required = [
        ISAAC / "kit/python/bin/python3", ISAAC / "setup_python_env.sh", ISAAC / "kit/libcarb.so",
        ISAAC / "exts/isaacsim.ros2.bridge/jazzy/lib/librmw_fastrtps_cpp.so",
        SCENE, SCENE.with_name("Smooth_Embers.usda"), SCENE.with_name("embers_gt.json"),
        WORLD / "terrain_meta.json", WORLD / "terrain_height.npy", WORLD / "world_gt.json",
        WORLD / "Spot_STEP2_refined_smooth_v2_low.usdc", SIM / "rl/.assets/spot.usd",
        SIM / "rl/.assets/spot_with_arm.usd", SIM / "rl/.assets/spot_stowed.usda",
        SIM / "spot_arm_excavate_bridge.py", SIM / "spot_rl_policy.py", SIM / "export_topview_map.py",
        RUNTIME / "litter_rake.py", RUNTIME / "setup_sensor_graph.py", RUNTIME / "spot_avoid_sensors.py",
        Path(os.environ.get("FIRE_DIGGER_RL_CKPT") or CHECKPOINT).expanduser().resolve(),
    ]
    if not args.headless:
        required.append(RUNTIME / "spot_follow_camera.py")
    if not args.headless and not args.no_thermal:
        model = VISION / "model.pt" if (VISION / "model.pt").is_file() else VISION / "best.pt"
        python = Path(os.getenv("YOLO_PYTHON", "~/.venvs/fire-digger-yolo/bin/python")).expanduser()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise SystemExit(f"YOLO Python 경로·권한 확인 {python}")
        required.extend([SIM / "spot_thermal_view.py", RUNTIME / "sky_thermal.py", RUNTIME / "spot_smoke.py",
                         SCENE.with_name("vision_smooth.yaml"), VISION / "ember_vision/yolo_utils.py",
                         Path(os.environ.get("YOLO_MODEL") or model).expanduser(),
                         python])
    missing = [str(p) for p in required if not p.is_file() or not p.stat().st_size]
    if missing:
        raise SystemExit("실행 파일 또는 에셋 누락\n" + "\n".join(missing))
    for path in required:
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
    domain = os.getenv("FIRE_DIGGER_DOMAIN_ID") or "116"
    if os.getenv("ROS_DOMAIN_ID") != domain or os.getenv("RMW_IMPLEMENTATION") != "rmw_fastrtps_cpp":
        raise SystemExit("저장소 루트에서 ./run_standalone.sh 로 실행하세요.")
    if args.debug:
        print(*required, sep="\n")
    print(f"[PC A] 파일 {len(required)}개 확인 · ROS_DOMAIN_ID={domain} · {SCENE}")


def load_module(path, **options):
    """단독 실행 진입점을 건너뛰고 이 저장소의 모듈을 새로 읽는다."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    vars(module).update(options)
    spec.loader.exec_module(module)
    return module


def attach_scene(stage):
    from pxr import UsdGeom

    if not stage or not stage.GetRootLayer().anonymous or stage.GetPrimAtPath("/World/Spot"):
        raise RuntimeError("새 장면에서만 실행할 수 있습니다.")
    # USD에 저장된 /Render는 제외한다. Spot, 센서 그래프와 카메라도 세션에서만 작성한다.
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    if not stage.OverridePrim("/World").GetReferences().AddReference(str(SCENE), "/World"):
        raise RuntimeError(f"맵 참조 실패 {SCENE}")
    for path in ("PostFireWorld/Terrain", "PostFireWorld/Litter", "PostFireSmoke"):
        if not stage.GetPrimAtPath("/World/" + path):
            raise RuntimeError(f"필수 장면 요소 누락 {path}")


async def setup_views(app, stack, load, thermal):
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
    if thermal:
        thermal.window.dock_in_window(first.title, ui.DockPosition.BOTTOM, 0.34)
        await app.next_update_async()
    second.dock_in_window(first.title, ui.DockPosition.RIGHT, 0.5)
    await app.next_update_async()
    load(RUNTIME / "spot_follow_camera.py")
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
    attach_scene(stage)
    for _ in range(5):
        await app.next_update_async()
    while context.get_stage_loading_status()[2]:
        await app.next_update_async()

    print("[PC A] 2/5 로봇 배치 전 탑뷰 촬영", "로컬 저장" if args.no_upload else "웹 업로드 시도")
    exporter = load_module(SIM / "export_topview_map.py", TOPVIEW_EMBEDDED=True)
    exporter.OUT_DIR = SIM / "maps"
    await exporter.run(upload=not args.no_upload)
    if not timeline.is_stopped():
        timeline.stop()
        await app.next_update_async()
    if context.get_stage() != stage:
        raise RuntimeError("초기화 중 장면이 변경됐습니다.")

    print("[PC A] 3/5 Spot·팔·갈퀴·Phase 5 준비")
    bridge = load_module(SIM / "spot_arm_excavate_bridge.py")
    # Script Editor용 자동 경로 탐색보다 이 실행 파일이 있는 저장소를 우선한다.
    bridge.ISAAC_SIM_DIR_CANDIDATES = (SIM,)
    bridge.RL_STOWED_USD_CANDIDATES = (str(SIM / "rl/.assets/spot_stowed.usda"),)
    drive = bridge.SpotArmExcavateBridge(WORLD, (0.0, 0.0))
    stack.callback(lambda: rclpy.shutdown() if rclpy.ok() else None)
    stack.callback(drive.cleanup)
    builtins._fire_digger_arm_bridge = drive
    await drive.setup()
    if not drive.litter_rake or len(drive.litter_rake.piles) != 2:
        raise RuntimeError("낙엽 더미 연결 실패")

    print("[PC A] 4/5 전면 카메라·사방 Depth·odom·TF 준비")
    load(RUNTIME / "setup_sensor_graph.py")
    stack.callback(builtins._fire_digger_odom_sub.unsubscribe)
    load(RUNTIME / "spot_avoid_sensors.py")
    for path in ("/World/Spot/body/camera_link/Camera", "/World/ROS_SensorGraph", "/World/ROS_AvoidDepthGraph"):
        if not stage.GetPrimAtPath(path):
            raise RuntimeError(f"센서 연결 실패 {path}")
    await app.next_update_async()

    print("[PC A] 5/5 관찰 화면 준비")
    if not args.headless:
        thermal = None
        if not args.no_thermal:
            load(SIM / "spot_thermal_view.py", LITTER_FOLDER=SCENE.parent)
            thermal = builtins._fire_digger_thermal_view
            if not thermal:
                raise RuntimeError("Thermal View 연결 실패")
            stack.callback(thermal.cleanup)
        await setup_views(app, stack, load, thermal)
    if args.no_play:
        print("[PC A] 준비 완료 · 수동 Play 대기")
        return
    timeline.play()
    stack.callback(timeline.stop)
    while not drive.ready:
        await app.next_update_async()
        if drive.init_failed:
            raise RuntimeError("Spot 기립 초기화 실패")
    print("[PC A] Play · Spot 기립 완료 · PC B 명령 대기")


def main():
    args = parse_args()
    preflight(args)
    if args.check:
        return
    if not args.headless and not os.getenv("DISPLAY"):
        raise SystemExit("GUI 디스플레이가 없습니다. --headless 옵션을 사용하세요.")
    sys.argv = sys.argv[:1]
    os.environ["FIRE_DIGGER_RL_CKPT"] = str(Path(os.getenv("FIRE_DIGGER_RL_CKPT") or CHECKPOINT).expanduser().resolve())
    from isaacsim import SimulationApp

    sim = SimulationApp({"headless": args.headless, "fast_shutdown": False, "window_width": 1920,
                         "window_height": 1080, "multi_gpu": False})
    try:
        with ExitStack() as stack:
            async def startup():
                await asyncio.wait_for(prepare(args, stack), timeout=300)

            sim.run_coroutine(startup())
            while sim.is_running():
                sim.update()
    except KeyboardInterrupt:
        print("[PC A] 종료 요청")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
