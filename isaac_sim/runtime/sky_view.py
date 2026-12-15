"""Smooth 원본·V2 장면을 위에서 내려다보는 진단용 카메라와 3분할 창을 만든다.
Replicator의 같은 카메라에서 RGB·시맨틱·깊이를 읽어 sky_thermal.py에 전달한다.
카메라는 세션에만 추가한다. ROS, Spot, 학습 설정은 변경하지 않는다.
"""
import asyncio
import builtins
import os
import runpy
import sys
import time
from pathlib import Path

import omni.kit.app
import omni.replicator.core as rep
import omni.ui as ui
import omni.usd
from pxr import Gf, Usd, UsdGeom

import numpy as np


HERE = Path(os.environ.get("FIRE_DIGGER_SKY_VIEW", globals().get("__file__", ""))).resolve().parent
if not (HERE / "sky_thermal.py").is_file():
    HERE = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/runtime"
CAM = "/World/Check/Cameras/SkyThermal"
APP = omni.kit.app.get_app()
APP.get_extension_manager().set_extension_enabled_immediate("omni.pip.compute", True)
sys.path.insert(0, str(HERE.parents[1] / "ros2_ws/src/ember_vision"))
try:
    model = runpy.run_path(str(HERE / "sky_thermal.py"))
finally:
    sys.path.pop(0)


class SkyView:
    def __init__(self):
        self.ctx = omni.usd.get_context()
        self.stage_id = self.ctx.get_stage_id()
        self.stage = self.ctx.get_stage()
        smoke = self.stage.GetPrimAtPath("/World/PostFireSmoke") if self.stage else None
        # 더 강한 낙엽 시험 레이어가 있으면 원본의 노출 잔불 좌표를 사용하지 않는다.
        layers = [Path(spec.layer.realPath) for spec in smoke.GetPrimStack()] if smoke else []
        folder = next((layer.parent for name in ("effects_litter", "effects_capture")
                       for layer in layers if layer.name == "Smooth_Embers.usda" and layer.parent.name == name), None)
        if not folder:
            raise RuntimeError("먼저 smooth_effects.sh sky 또는 litter로 촬영 장면을 여세요.")
        self.pipeline = model["SkyThermal"](folder)
        self.spread = self.boxes = True
        self.ann = {}
        self.rp = self.task = self.window = None
        self.index = -1
        self.version = 0

    def start(self):
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if self.stage.GetPrimAtPath(CAM):
                raise RuntimeError(f"카메라 경로 사용 중: {CAM}")
            cam = UsdGeom.Camera.Define(self.stage, CAM)
            cam.CreateHorizontalApertureAttr(model["APERTURE"])
            cam.CreateVerticalApertureAttr(model["APERTURE"])
            cam.CreateFocalLengthAttr(model["FOCAL"])
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 30.0))
            self.translate = cam.AddTranslateOp()
            self.translate.Set(Gf.Vec3d(*model["FULL"]))
        self.position = model["FULL"]
        if self.pipeline.litter:
            self.move(0)
        size = model["SIZE"]
        self.rp = rep.create.render_product(CAM, (size, size))
        for name in ("rgb", "semantic_segmentation", "distance_to_image_plane"):
            args = {"init_params": {"colorize": False}} if name == "semantic_segmentation" else {}
            ann = rep.AnnotatorRegistry.get_annotator(name, **args)
            ann.attach([self.rp])
            self.ann[name] = ann
        panel = model["PANEL"]
        self.window = ui.Window("Smooth | Sky Thermal View", width=panel*3+24, height=panel+128)
        self.provider = ui.ByteImageProvider()
        with self.window.frame:
            with ui.VStack(spacing=5):
                with ui.HStack(height=23, spacing=5):
                    ui.Button("전체 맵", clicked_fn=lambda: self.move(-1))
                    if self.pipeline.litter:
                        ui.Button("낙엽 1", clicked_fn=lambda: self.move(0))
                        ui.Button("낙엽 2", clicked_fn=lambda: self.move(1))
                    ui.Button("이전 잔불", clicked_fn=lambda: self.move((max(0, self.index)-1) % len(self.pipeline.sources)))
                    ui.Button("다음 잔불", clicked_fn=lambda: self.move(self.index+1))
                    self.heat_btn = ui.Button("열 번짐 ON", clicked_fn=self.toggle_heat)
                    self.box_btn = ui.Button("탐지 표시 ON", clicked_fn=self.toggle_boxes)
                with ui.HStack(height=18, spacing=0):
                    titles = ("RGB  |  낙엽 · 연기", "Semantic  |  낙엽 · 갈색") if self.pipeline.litter else (
                        "RGB  |  열원 후보", "Semantic  |  잔불 · 하늘색")
                    for title in (*titles, "Thermal  |  최고 온도 (°C)"):
                        ui.Label(title, alignment=ui.Alignment.CENTER, width=panel)
                ui.ImageWithProvider(self.provider, width=3*panel, height=panel)
                self.status = ui.Label("상공 카메라 준비 중 · 화면이 멈추면 Play를 누르세요.", height=20)
        self.window.set_visibility_changed_fn(lambda shown: None if shown else self.close())
        self.ready_at = 5
        self.task = asyncio.ensure_future(self.update())

    def move(self, idx):
        sources = self.pipeline.sources
        self.index = -1 if idx == -1 else idx % len(sources)
        self.position = model["FULL"]
        if self.index >= 0:
            x, y, z = sources[self.index]["position"]
            self.position = (x, y, z + 3.5)
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.translate.Set(Gf.Vec3d(*self.position))
        self.version += 1
        self.ready_at = 5

    def toggle_heat(self):
        self.spread = not self.spread
        self.heat_btn.text = "열 번짐 " + ("ON" if self.spread else "OFF")
        self.version += 1

    def toggle_boxes(self):
        self.boxes = not self.boxes
        self.box_btn.text = "탐지 표시 " + ("ON" if self.boxes else "OFF")
        self.version += 1

    def read(self):
        rgb = self.ann["rgb"].get_data()
        sem = self.ann["semantic_segmentation"].get_data()
        depth = self.ann["distance_to_image_plane"].get_data()
        if not isinstance(sem, dict) or not getattr(rgb, "size", 0) or not getattr(depth, "size", 0):
            return None
        ids = np.asarray(sem["data"]).squeeze()
        depth = np.asarray(depth, dtype=np.float32).squeeze()
        if ids.shape != depth.shape or ids.shape != rgb.shape[:2] or ids.shape != (model["SIZE"],)*2:
            return None
        return (rgb[:, :, :3].copy(), ids.copy(), dict(sem["info"]["idToLabels"]), depth.copy(),
                self.position, self.spread, self.boxes)

    async def update(self):
        loop = asyncio.get_running_loop()
        last_error = None
        next_time = 0.
        while self.window:
            await APP.next_update_async()
            if self.ctx.get_stage_id() != self.stage_id:
                self.close()
                return
            if self.ready_at:
                self.ready_at -= 1
                continue
            if time.monotonic() < next_time:
                continue
            next_time = time.monotonic() + .25
            try:
                args = self.read()
                if args is None:
                    self.status.text = "RGB · Semantic · Depth 대기 중 · Play를 눌러 주세요."
                    continue
                version = self.version
                rgba, ambient, blobs, hot = await loop.run_in_executor(None, self.pipeline.frame, *args)
                if self.version != version or not self.window:
                    continue
                self.provider.set_data_array(rgba, [rgba.shape[1], rgba.shape[0]])
                name = "전체 맵" if self.index < 0 else f"Ember_{self.index:02d} 상공"
                if self.pipeline.litter and 0 <= self.index < 2:
                    name = f"낙엽 {self.index+1} 상공"
                self.status.text = (f"{name}    |    열원 후보 {len(blobs)}개    |    잔불 라벨 {hot} px"
                                    f"    |    추정 배경 {ambient:.1f}°C    |    기준 +{self.pipeline.detector.delta_threshold_k:g}°C"
                                    "    |    가상 열화상 · 단일 프레임")
                last_error = None
            except Exception as error:
                self.status.text = f"카메라 대기 · {type(error).__name__}: {error}"
                if str(error) != last_error:
                    print("[Sky]", self.status.text)
                    last_error = str(error)

    def close(self):
        window, self.window = self.window, None
        if self.task:
            self.task.cancel()
            self.task = None
        for ann in self.ann.values():
            try:
                ann.detach([self.rp])
            except Exception as error:
                print("[Sky] 센서 해제", error)
        self.ann.clear()
        if self.rp:
            self.rp.destroy()
            self.rp = None
        if hasattr(self, "translate") and self.ctx.get_stage_id() == self.stage_id:
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.stage.RemovePrim(CAM)
            del self.translate
        if window:
            window.destroy()


previous = getattr(builtins, "_fire_digger_sky_view", None)
if previous:
    previous.close()
view = SkyView()
try:
    view.start()
except Exception:
    view.close()
    raise
builtins._fire_digger_sky_view = view
