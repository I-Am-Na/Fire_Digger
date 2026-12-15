"""1차 통합용 PC A 일괄 실행: 기존 PostFire 잔불·연기를 재사용하고 없으면 잔불 생성을 선택한다.
Script Editor에서 Stop 상태로 실행한다. runtime/의 보행·센서·회피·속도 구동을 순서대로 연결한다.
각 스크립트 파일은 수정하지 않고 그대로 exec 함. spot_goto 의 비동기 Spot 배치("Spot 배치 완료")를 기다린 뒤 다음 단계로 넘어감. 단계마다 성공 여부를 확인하고 실패하면 멈춤.
결과 토픽: /camera/rgb·depth·semantic·camera_info·semantic_labels, /odom, /tf, /tf_static, /clock, /spot/{front,back,left,right}/depth·camera_info 발행, /cmd_vel 구독, /goal_pose 발행 (각 스크립트 설명 참고).
Python 실행 상태(보행 정책·콜백·rclpy 노드)는 USD 에 저장되지 않으므로, 저장한 USD 를 다시 열 때마다 이 스크립트를 다시 실행해야 함.
"""
import asyncio
import builtins
import time
from pathlib import Path

import omni.kit.app
import omni.timeline
import omni.usd

# ---------------- 설정 ----------------
RUN_EMBERS = "auto"        # "auto": /World/Embers 가 없을 때만 create_embers.py 실행 | True: 항상 다시 생성 | False: 건너뜀
AUTO_PLAY = False          # True 면 마지막에 Play(▶)까지 누름
SPOT_TIMEOUT_S = 60.0      # spot_goto.py 의 Spot 배치를 기다리는 최대 시간 (실제 시간)
EMBER_ROOT = "/World/Embers"
SENSOR_GRAPH = "/World/ROS_SensorGraph"
AVOID_GRAPH = "/World/ROS_AvoidDepthGraph"
# Script Editor 에는 __file__ 이 없으므로 PC마다 다른 저장소 위치를 차례로 찾음
CANDIDATE_DIRS = [Path.home() / "rokey3_ws/Fire_Digger/isaac_sim", Path.home() / "workspace/Fire_Digger/isaac_sim",
                  Path.home() / "Fire_Digger/isaac_sim"]
TAG = "[run_all]"


def _isaac_dir():
    here = globals().get("__file__")
    dirs = ([Path(here).resolve().parent] if here else []) + CANDIDATE_DIRS
    for d in dirs:
        if (d / "runtime" / "spot_goto.py").is_file():
            return d
    return None


def _exec(path):
    """스크립트를 Script Editor 에서 실행한 것처럼 새 전역 공간에서 실행."""
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    exec(code, {"__name__": "__main__", "__file__": str(path), "__builtins__": builtins})


def _prim_ok(path):
    return omni.usd.get_context().get_stage().GetPrimAtPath(path).IsValid()


async def _wait_spot(app):
    t0 = time.monotonic()
    while time.monotonic() - t0 < SPOT_TIMEOUT_S:
        await app.next_update_async()
        g = getattr(builtins, "_fire_digger_spot_goto", None)
        if g is not None and g.spot is not None and g._tl_sub is not None:
            return True
    return False


async def _run():
    app = omni.kit.app.get_app()
    isaac_dir = _isaac_dir()
    if isaac_dir is None:
        print(f"{TAG} 중단: isaac_sim 폴더를 못 찾음 → CANDIDATE_DIRS 에 이 PC의 경로를 추가하세요")
        return
    tl = omni.timeline.get_timeline_interface()
    if tl.is_playing():
        tl.stop()
        print(f"{TAG} Play 중이라 Stop 함 (Spot 보행 정책은 PLAY 이벤트에서 초기화되므로 스크립트 실행 후 Play 해야 함)")
        await app.next_update_async()

    runtime_dir = isaac_dir / "runtime"
    steps = []
    existing = next((path for path in ("/World/PostFireWorld/Embers", EMBER_ROOT) if _prim_ok(path)), None)
    if _prim_ok("/World/PostFireSmoke"):
        import carb.settings
        app.get_extension_manager().set_extension_enabled_immediate("omni.flowusd", True)
        carb.settings.get_settings().set("/rtx/flow/enabled", True)
    if RUN_EMBERS is True or (RUN_EMBERS == "auto" and existing is None):
        steps.append((isaac_dir / "create_embers.py", lambda: _prim_ok(EMBER_ROOT)))
    else:
        print(f"{TAG} create_embers.py 건너뜀 ({existing}, RUN_EMBERS={RUN_EMBERS})")
    steps += [
        (runtime_dir / "spot_goto.py", None),
        (runtime_dir / "setup_sensor_graph.py", lambda: _prim_ok(SENSOR_GRAPH)),
        (runtime_dir / "spot_avoid_sensors.py", lambda: _prim_ok(AVOID_GRAPH)),
        (runtime_dir / "spot_cmd_vel_drive.py", lambda: getattr(builtins, "_fire_digger_cmd_vel_drive", None) is not None),
    ]

    for i, (path, check) in enumerate(steps, 1):
        name = path.name
        print(f"{TAG} ({i}/{len(steps)}) {name} 실행")
        try:
            _exec(path)
        except Exception as e:  # 다음 단계는 앞 단계 결과가 필요하므로 멈춤
            print(f"{TAG} 중단: {name} 실행 중 오류 {type(e).__name__}: {e}")
            return
        if name == "spot_goto.py":
            if not await _wait_spot(app):
                print(f"{TAG} 중단: {SPOT_TIMEOUT_S:.0f}s 안에 \"Spot 배치 완료\"가 안 됨 → 콘솔 오류 확인")
                return
        else:
            await app.next_update_async()
            if check is not None and not check():
                print(f"{TAG} 중단: {name} 결과 확인 실패 → 위 콘솔 메시지 확인")
                return

    print(f"{TAG} 완료: {len(steps)}단계 성공 ({isaac_dir})")
    if AUTO_PLAY:
        tl.play()
        print(f"{TAG} Play(▶) 시작")
    else:
        print(f"{TAG} 상단 Play(▶)를 누르세요. 다시 실행하려면 Stop 후 이 스크립트를 다시 실행")


asyncio.ensure_future(_run())
