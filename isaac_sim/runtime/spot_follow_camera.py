"""Isaac Sim 5.1 Script Editor에서 Spot 배치와 센서 설정 후 실행하는 관찰용 카메라다.
Spot 몸체의 위치와 수평 방향만 읽고, 두 카메라는 USD 세션에만 만든다. ROS 센서와 원본 맵은 건드리지 않는다.
뷰포트 클릭 후 1 후방 추적, 2 상공 추적, 3 SpotFrontView, 4 Perspective, Y 추적 정지·재개, 휠 줌.
종료는 import builtins; builtins._fire_digger_follow_camera.cleanup() 으로 한다. 다시 실행하면 이전 연결을 정리한다.
"""
import builtins
import math
import time

import carb.input
import omni.appwindow
import omni.kit.app
import omni.ui as ui
import omni.usd
from omni.kit.viewport.utility import post_viewport_message
from omni.kit.viewport.window import get_viewport_window_instances
from pxr import Gf, Sdf, Usd, UsdGeom


class SpotFollowCamera:
    TOP = "/SpotTopFollow"
    CHASE = "/SpotThirdPerson"
    FREE = "/OmniverseKit_Persp"
    UP = Gf.Vec3d(0, 0, 1)

    def __init__(self):
        self.context = omni.usd.get_context()
        self.stage = self.context.get_stage()
        self.stage_id = self.context.get_stage_id()
        windows = sorted(self._windows(), key=lambda w: w.title)
        if not self.stage or not windows:
            raise RuntimeError("맵과 뷰포트를 먼저 여세요.")
        root = self.stage.GetPrimAtPath("/World/Spot")
        body = next((p for p in Usd.PrimRange(root) if p.GetName() == "body"), None) if root else None
        if not body:
            raise RuntimeError("Spot 배치 완료 후 다시 실행하세요.")
        self.body = str(body.GetPath())
        self.front = self.body + "/camera_link/SpotFrontView"
        self.original = {w.title: str(w.viewport_api.camera_path) for w in windows}
        self.unit = 1.0 / UsdGeom.GetStageMetersPerUnit(self.stage)
        self.transforms = {}
        # 이전 실행의 카메라가 남아 있어도 해당 프림을 수정하거나 삭제하지 않는다.
        self.TOP = self._available_path(self.TOP)
        self.CHASE = self._available_path(self.CHASE)
        self.zoom = {self.TOP: 1.0, self.CHASE: 1.0}
        self.paused = set()
        self.center = None
        self.yaw = 0.0
        self.last_time = 0.0
        app_window = omni.appwindow.get_default_app_window()
        self.input = carb.input.acquire_input_interface()
        self.keyboard = app_window.get_keyboard()
        self.mouse = app_window.get_mouse()
        self.keys = self.wheel = self.update = None

    @staticmethod
    def _windows():
        return [w for w in get_viewport_window_instances() if w.visible and w.viewport_api]

    def _available_path(self, base):
        path = base
        index = 0
        while self.stage.GetPrimAtPath(path):
            index += 1
            path = f"{base}_{index}"
        return path

    def start(self):
        stage = self.stage
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for path in self.zoom:
                cam = UsdGeom.Camera.Define(stage, path)
                self.transforms[path] = cam.AddTransformOp()
                cam.CreateFocalLengthAttr(17.0)
                cam.CreateHorizontalApertureAttr(20.955)
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.05 * self.unit, 200 * self.unit))
                cam.GetPrim().CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool).Set(True)
        self._track()
        for window, path in zip(sorted(self._windows(), key=lambda w: w.title), (self.CHASE, self.TOP)):
            self._select(window, path)
        self.keys = self.input.subscribe_to_keyboard_events(self.keyboard, self._key)
        self.wheel = self.input.subscribe_to_mouse_events(self.mouse, self._scroll)
        stream = omni.kit.app.get_app().get_update_event_stream()
        self.update = stream.create_subscription_to_pop(self._update, name="Spot follow camera")
        print("[Spot] 뷰포트 클릭 후 1 후방 / 2 상공 / 3 전면 / 4 자유 / Y 추적 정지·재개 / 휠 줌")

    def _select(self, window, path):
        view = window.viewport_api
        self.original.setdefault(window.title, str(view.camera_path))
        if path == self.front and not self.stage.GetPrimAtPath(path):
            post_viewport_message(view, "Run setup_sensor_graph.py first")
            return
        if path in self.transforms:
            self.paused.discard(path)
        view.camera_path = path
        print(f"[Spot] {window.title} {path}")
        post_viewport_message(view, path.rsplit("/", 1)[-1])

    def _key(self, event):
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return True
        if event.modifiers & (carb.input.KEYBOARD_MODIFIER_FLAG_ALT | carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT |
                              carb.input.KEYBOARD_MODIFIER_FLAG_CONTROL | carb.input.KEYBOARD_MODIFIER_FLAG_SUPER):
            return True
        window = next((w for w in self._windows() if w.focused), None)
        if window is None:
            return True
        view = window.viewport_api
        path = str(view.camera_path)
        key = carb.input.KeyboardInput
        views = {key.KEY_1: self.CHASE, key.KEY_2: self.TOP, key.KEY_3: self.front, key.KEY_4: self.FREE}
        if event.input in views:
            self._select(window, views[event.input])
        elif event.input == key.Y and path in self.transforms:
            self.paused.symmetric_difference_update({path})
            post_viewport_message(view, "Follow paused" if path in self.paused else "Follow ON")
        else:
            return True
        return False

    def _scroll(self, event):
        if event.type != carb.input.MouseEventType.SCROLL:
            return True
        window = next((w for w in self._windows() if w.focused), None)
        if window is None:
            return True
        path = str(window.viewport_api.camera_path)
        if path in self.paused or path not in self.transforms or not event.scrollDelta[1]:
            return True
        frame = window.frame
        dpi = ui.Workspace.get_dpi_scale()
        x, y = self.input.get_mouse_coords_pixel(self.mouse)
        if not (0 <= x / dpi - frame.screen_position_x < frame.computed_width and
                0 <= y / dpi - frame.screen_position_y < frame.computed_height):
            return True
        factor = 0.9 if event.scrollDelta[1] > 0 else 1 / 0.9
        self.zoom[path] = min(2.5, max(0.55, self.zoom[path] * factor))
        return False

    def _pose(self, body):
        # 센서 그래프와 같은 물리 포즈를 우선한다. Play 전과 Stop 직후에는 USD에 배치된 몸체를 따른다.
        for name in ("_fire_digger_phase5_drive", "_fire_digger_arm_bridge",
                     "_fire_digger_spot_goto", "_fire_digger_spot_test"):
            driver = getattr(builtins, name, None)
            if not getattr(driver, "ready", False) or getattr(driver, "spot", None) is None:
                continue
            try:
                xyz, q = driver.spot.robot.get_world_pose()
                pos = Gf.Vec3d(*map(float, xyz)) * self.unit
                w, x, y, z = map(float, q)
                return pos, math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            except (RuntimeError, AttributeError, TypeError, ValueError):
                break
        pose = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        forward = pose.TransformDir(Gf.Vec3d(1, 0, 0))
        return pose.ExtractTranslation(), math.atan2(forward[1], forward[0])

    def _track(self):
        body = self.stage.GetPrimAtPath(self.body)
        if not body:
            self.center = None
            return
        pos, heading = self._pose(body)
        if not all(math.isfinite(v) for v in (*pos, heading)):
            return
        now = time.monotonic()
        dt = now - self.last_time
        self.last_time = now
        # 순간이동·Stop 복귀 시 즉시 재배치한다. 보행 중에는 높이와 회전 진동을 더 많이 줄인다.
        if self.center is None or dt > 0.5 or (pos - self.center).GetLength() > 2 * self.unit:
            self.center, self.yaw = pos, heading
        else:
            delta = pos - self.center
            xy = 1 - math.exp(-dt / 0.07)
            z = 1 - math.exp(-dt / 0.22)
            self.center += Gf.Vec3d(delta[0] * xy, delta[1] * xy, delta[2] * z)
            turn = math.remainder(heading - self.yaw, 2 * math.pi)
            self.yaw += turn * (1 - math.exp(-dt / 0.14))

        # 한 번 읽은 몸체 자세로 두 뷰포트를 동시에 갱신한다. 포커스는 단축키에만 사용한다.
        for path in self.transforms:
            if path not in self.paused:
                self._place(path)

    def _place(self, path):
        scale = self.unit * self.zoom[path]
        if path == self.TOP:
            # 월드 +Y가 항상 화면 위쪽이다. 기본 높이 5 m, 내려다보는 각도 약 55도.
            eye = self.center + Gf.Vec3d(0, -3.5, 5) * scale
            target = self.center
        else:
            direction = Gf.Vec3d(math.cos(self.yaw), math.sin(self.yaw), 0)
            eye = self.center + (self.UP * 1.6 - direction * 2.7) * scale
            target = self.center + direction * (0.6 * self.unit)
        matrix = Gf.Matrix4d().SetLookAt(eye, target, self.UP).GetInverse()
        op = self.transforms[path]
        if op.Get() != matrix:
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                op.Set(matrix)

    def _update(self, _event):
        try:
            if self.context.get_stage_id() != self.stage_id:
                self.cleanup()
                return
            self._track()
        except Exception:
            self.cleanup()
            raise

    def cleanup(self):
        self.update = None
        if self.keys is not None:
            self.input.unsubscribe_to_keyboard_events(self.keyboard, self.keys)
            self.keys = None
        if self.wheel is not None:
            self.input.unsubscribe_to_mouse_events(self.mouse, self.wheel)
            self.wheel = None
        if getattr(builtins, "_fire_digger_follow_camera", None) is self:
            builtins._fire_digger_follow_camera = None
        if self.transforms:
            try:
                if self.context.get_stage_id() == self.stage_id:
                    for window in self._windows():
                        view = window.viewport_api
                        if str(view.camera_path) in self.transforms:
                            original = self.original.get(window.title, self.FREE)
                            view.camera_path = (original if original not in self.transforms
                                                and self.stage.GetPrimAtPath(original) else self.FREE)
            finally:
                with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                    for path in self.transforms:
                        self.stage.RemovePrim(path)
                self.transforms.clear()


def install_follow_camera():
    old = getattr(builtins, "_fire_digger_follow_camera", None)
    if old is not None:
        old.cleanup()
    camera = SpotFollowCamera()
    try:
        camera.start()
    except Exception:
        camera.cleanup()
        raise
    builtins._fire_digger_follow_camera = camera


install_follow_camera()
