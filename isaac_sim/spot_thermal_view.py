"""Spot 카메라 실시간 열감지 뷰어: Play 중 Spot 몸체 카메라 영상을 받아 [RGB+OpenCV 탐지 박스 | semantic(온도별 색) | 가상 열화상+윤곽]을 Isaac 창에 실시간 표시.
연동: setup_sensor_graph.py(ROBOT="spot")가 만든 /World/Spot/.../body/camera_link/Camera, Replicator rgb·semantic_segmentation·distance_to_image_plane·camera_params.
  처리 로직은 check_thermal_pipeline.py(15:47 검증)와 같음: semantic class=exposed_ember + temperature 라벨 → 열화상 강도 → OpenCV 연결요소 탐지 → depth 로 월드 좌표.
순서: spot_goto.py → setup_sensor_graph.py → 이 스크립트 → Play. 영상은 ROS 센서 그래프의 render product에 annotator를 붙여 받음
  (Play 후 경로가 생기면 연결. Replicator로 따로 만든 render product는 Play 중 갱신이 안 되는 경우가 있어서). 기존 파일은 바꾸지 않음. 끄기: builtins._fire_digger_thermal_view.cleanup()
"""
import builtins
import time

import numpy as np
import omni.graph.core as og
import omni.kit.app
import omni.replicator.core as rep
import omni.timeline
import omni.ui as ui
import omni.usd
from pxr import Gf, Usd, UsdGeom

# ---------------- 설정 ----------------
SPOT_PATH = "/World/Spot"
CAMERA_SUFFIX = "camera_link/Camera"   # setup_sensor_graph.py 가 body 아래 만드는 카메라
GRAPH_RP_ATTR = "/World/ROS_SensorGraph/RenderProduct.outputs:renderProductPath"   # setup_sensor_graph.py 의 render product
OWN_RP_AFTER_FRAMES = 300              # 이 프레임 수 동안 그래프 render product 를 못 찾으면 자체 render product 생성
RES = (640, 480)                       # INTERFACE_SPEC 과 같은 해상도 (자체 render product 일 때)
PANEL = (320, 240)                     # 창에 보일 패널 1개 크기
UPDATE_EVERY = 3                       # 앱 프레임 N개마다 처리 (부하 조절)
LOG_PERIOD_S = 2.0                     # 콘솔 탐지 로그 주기 (실제 시간)

EMBER_CLASS = "exposed_ember"
EMBER_DEFAULT_TEMP_C = 300.0           # temperature 라벨이 없을 때
# 열화상 온도→강도 매핑 (check_thermal_pipeline.py 와 같은 값). "wide"는 테스트 전용, 명세 변경 아님
THERMAL_MODE = "wide"
THERMAL_MAPS = {
    "spec": {"temp_c": (220.0, 380.0), "intensity": (220.0, 255.0), "hot_intensity": 200},
    "wide": {"temp_c": (100.0, 900.0), "intensity": (80.0, 255.0), "hot_intensity": 65},
}
TMAP = THERMAL_MAPS[THERMAL_MODE]
HOT_INTENSITY = TMAP["hot_intensity"]
MIN_BLOB_PX = 20                       # 이보다 작은 고열 영역은 노이즈로 무시
DEPTH_RANGE_M = (0.15, 15.0)           # INTERFACE_SPEC depth 유효 범위
CLASS_COLORS = {"tree": (40, 160, 40), "ground": (90, 90, 90), "UNLABELLED": (40, 40, 40), "BACKGROUND": (0, 0, 0)}


def _import_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        mgr = omni.kit.app.get_app().get_extension_manager()
        mgr.set_extension_enabled_immediate("omni.pip.compute", True)   # opencv-python-headless 번들
        import cv2
        return cv2


def _find_camera(stage):
    root = stage.GetPrimAtPath(SPOT_PATH)
    if not root.IsValid():
        return None
    for p in Usd.PrimRange(root):
        if p.IsA(UsdGeom.Camera) and str(p.GetPath()).endswith(CAMERA_SUFFIX):
            return str(p.GetPath())
    return None


def _labels_of(info, sid):
    lab = info.get(str(sid), info.get(sid, {}))
    return lab if isinstance(lab, dict) else {"class": str(lab)}


def _temp_of(lab):
    if EMBER_CLASS not in str(lab.get("class", "")):
        return None
    try:
        return float(str(lab.get("temperature", "")).split(",")[0])
    except ValueError:
        return EMBER_DEFAULT_TEMP_C


def _temp_to_intensity(temp_c):
    (t0, t1), (i0, i1) = TMAP["temp_c"], TMAP["intensity"]
    return float(np.clip(i0 + (temp_c - t0) / (t1 - t0) * (i1 - i0), i0, i1))


def _intensity_to_temp(i):
    (t0, t1), (i0, i1) = TMAP["temp_c"], TMAP["intensity"]
    return t0 + (i - i0) / (i1 - i0) * (t1 - t0) if i >= i0 else 18 + (i - 20) / 30 * 10


def _temp_color(temp_c):
    """온도별 색: 파랑(저온) → 초록 → 노랑 → 빨강(고온)."""
    t0, t1 = TMAP["temp_c"]
    r = float(np.clip((temp_c - t0) / (t1 - t0), 0.0, 1.0))
    pts = [0.0, 0.33, 0.66, 1.0]
    cols = np.array([[40, 80, 255], [0, 220, 120], [255, 220, 0], [255, 20, 0]], np.float32)
    return tuple(int(np.interp(r, pts, cols[:, c])) for c in range(3))


class ThermalView:
    def __init__(self):
        self.cv2 = _import_cv2()
        self.rp = None                 # 자체 render product (대안 경로일 때만)
        self.rp_path = None            # annotator 를 붙인 render product 경로
        self.cam_path = None
        self.annots = {}
        self.window = None
        self.provider = None
        self.label = None
        self._sub = None
        self.frame = 0
        self.next_log = 0.0
        self.last_t = None
        self.fps = 0.0
        self.mpu = 1.0

    # ---------- 구성 ----------
    def setup(self):
        stage = omni.usd.get_context().get_stage()
        self.mpu = UsdGeom.GetStageMetersPerUnit(stage)
        cam = _find_camera(stage)
        if cam is None:
            print(f"[thermal_view] 중단: {SPOT_PATH} 아래 '{CAMERA_SUFFIX}' 없음 → spot_goto.py, setup_sensor_graph.py"
                  "(ROBOT=\"spot\")를 먼저 실행하세요.")
            return False
        self.cam_path = cam

        w, h = PANEL[0] * 3, PANEL[1]
        self.window = ui.Window("Spot Thermal View", width=w + 20, height=h + 70)
        self.provider = ui.ByteImageProvider()
        with self.window.frame:
            with ui.VStack(spacing=4):
                ui.Label("RGB + OpenCV 탐지  |  semantic (온도별 색)  |  가상 열화상 (INFERNO + 윤곽)", height=18)
                ui.ImageWithProvider(self.provider, width=w, height=h)
                self.label = ui.Label("Play(▶)를 누르면 시작", height=18)
        self._sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self._on_update)
        print(f"[thermal_view] 시작: 카메라 {cam}, Play 후 센서 그래프 render product 에 연결, 앱 프레임 {UPDATE_EVERY}개마다 처리, "
              f"THERMAL_MODE={THERMAL_MODE}. 끄기: builtins._fire_digger_thermal_view.cleanup()")
        return True

    def _attach(self, rp_path):
        self.annots = {
            "rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
            "sem": rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False}),
            "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
            "cam": rep.AnnotatorRegistry.get_annotator("camera_params"),
        }
        for a in self.annots.values():
            a.attach([rp_path])
        self.rp_path = rp_path
        print(f"[thermal_view] annotator 연결: {rp_path}")

    def _try_attach(self):
        """센서 그래프 render product 경로가 생기면 연결. 오래 못 찾으면 자체 render product 로 대체."""
        try:
            path = og.Controller.get(og.Controller.attribute(GRAPH_RP_ATTR))
        except Exception:
            path = None
        if path:
            self._attach(str(path))
            return True
        if self.frame >= OWN_RP_AFTER_FRAMES:
            print(f"[thermal_view] 센서 그래프 render product 없음 ({GRAPH_RP_ATTR}) → 자체 render product 생성")
            self.rp = rep.create.render_product(self.cam_path, RES)
            self._attach(self.rp.path)
            return True
        return False

    def cleanup(self):
        if self._sub is not None:
            self._sub.unsubscribe()
            self._sub = None
        for a in self.annots.values():
            try:
                a.detach()
            except Exception:
                pass
        self.annots = {}
        if self.rp is not None:
            try:
                self.rp.destroy()
            except Exception:
                pass
            self.rp = None
        if self.window is not None:
            self.window.destroy()
            self.window = None

    # ---------- 처리 ----------
    def _on_update(self, _e):
        if not omni.timeline.get_timeline_interface().is_playing():
            return
        self.frame += 1
        if self.frame % UPDATE_EVERY:
            return
        try:
            if self.rp_path is None and not self._try_attach():
                raise RuntimeError("센서 그래프 render product 대기 중 (setup_sensor_graph.py 실행 · Play 확인)")
            self._process()
        except Exception as ex:                       # 첫 프레임 등 데이터 미준비
            if self.label is not None:
                self.label.text = f"대기 중: {type(ex).__name__}: {ex}"

    def _process(self):
        cv2 = self.cv2
        rgb = self.annots["rgb"].get_data()
        sem = self.annots["sem"].get_data()
        depth = self.annots["depth"].get_data()
        cam = self.annots["cam"].get_data()
        if rgb is None or getattr(rgb, "size", 0) == 0 or not isinstance(sem, dict):
            raise RuntimeError(f"영상 데이터 없음 (rgb {type(rgb).__name__} {getattr(rgb, 'shape', None)}, "
                               f"sem {type(sem).__name__}, rp {self.rp_path})")
        rgb = np.ascontiguousarray(rgb[:, :, :3])
        ids = np.asarray(sem["data"]).astype(np.int64)
        info = sem["info"]["idToLabels"]
        depth = np.asarray(depth, np.float32) * self.mpu
        H, W = ids.shape

        # semantic → 열화상 강도 · 온도별 색
        gray = np.random.default_rng().normal(35, 4, ids.shape).clip(20, 50)
        sem_color = np.zeros((H, W, 3), np.uint8)
        for key in info:
            sid = int(key)
            lab = _labels_of(info, sid)
            m = ids == sid
            temp = _temp_of(lab)
            if temp is not None:
                gray[m] = _temp_to_intensity(temp)
                sem_color[m] = _temp_color(temp)
            else:
                cls = str(lab.get("class", ""))
                for name, col in CLASS_COLORS.items():
                    if name in cls:
                        sem_color[m] = col
                        break
        gray = gray.astype(np.uint8)
        thermal = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

        # 카메라 내부·외부 파라미터 (camera_params: view 행렬 = world→camera, 행벡터 규약)
        f = float(cam["cameraFocalLength"])
        ap_w = float(cam["cameraAperture"][0])
        fx = fy = f / ap_w * W
        cx, cy = W / 2.0, H / 2.0
        cam_to_world = Gf.Matrix4d(*[float(v) for v in np.asarray(cam["cameraViewTransform"]).ravel()]).GetInverse()

        # OpenCV 고열 영역 탐지
        mask = (gray >= HOT_INTENSITY).astype(np.uint8)
        n, lab_img, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(thermal, contours, -1, (0, 255, 255), 1)
        rgb_draw = rgb.copy()
        dets = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < MIN_BLOB_PX:
                continue
            blob = lab_img == i
            d = depth[blob]
            d = d[np.isfinite(d) & (d >= DEPTH_RANGE_M[0]) & (d <= DEPTH_RANGE_M[1])]
            temp = _intensity_to_temp(int(gray[blob].max()))
            txt = f"{temp:.0f}C"
            world = None
            if d.size:
                vs, us = np.nonzero(blob)
                u, v, dist = float(us.mean()), float(vs.mean()), float(np.median(d))
                pc = Gf.Vec3d((u - cx) / fx * dist / self.mpu, -(v - cy) / fy * dist / self.mpu, -dist / self.mpu)
                pw = cam_to_world.Transform(pc) * self.mpu
                world = (round(pw[0], 2), round(pw[1], 2), round(pw[2], 2))
                txt += f" {dist:.1f}m ({world[0]:.1f},{world[1]:.1f})"
            dets.append({"px": area, "temp_c": round(temp, 1), "world_xyz": world})
            for img in (rgb_draw, thermal):
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 255), 2)
                cv2.putText(img, txt, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # 표시
        panels = [cv2.resize(p, PANEL, interpolation=cv2.INTER_AREA) for p in (rgb_draw, sem_color, thermal)]
        view = np.concatenate(panels, axis=1)
        rgba = np.concatenate([view, np.full((*view.shape[:2], 1), 255, np.uint8)], axis=2)
        self.provider.set_data_array(np.ascontiguousarray(rgba), [view.shape[1], view.shape[0]])

        now = time.monotonic()
        if self.last_t is not None:
            self.fps = 0.8 * self.fps + 0.2 / max(now - self.last_t, 1e-3)
        self.last_t = now
        self.label.text = (f"탐지 {len(dets)}개  " + "  ".join(f"{d['temp_c']:.0f}C@{d['world_xyz']}" for d in dets[:4])
                           + f"   | 처리 {self.fps:.1f} fps")
        if now >= self.next_log:
            self.next_log = now + LOG_PERIOD_S
            print(f"[thermal_view] 탐지 {len(dets)}개: {dets}")


# 재실행 시 이전 뷰어 정리
_prev = getattr(builtins, "_fire_digger_thermal_view", None)
if _prev is not None:
    _prev.cleanup()
_view = ThermalView()
builtins._fire_digger_thermal_view = _view if _view.setup() else None
