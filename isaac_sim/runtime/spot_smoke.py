"""Spot Thermal View의 RGB 한 장에서 ember_vision의 YOLO 연기 상자와 신뢰도를 얻는다.
Isaac Sim과 다른 Python 환경에서 모델을 한 번 로드하고 로컬 소켓으로만 통신한다.
이전 프레임의 상자를 재사용하지 않으며 ROS 토픽을 발행하지 않는다.
"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

VISION = Path(__file__).resolve().parents[2] / "ros2_ws/src/ember_vision"
SIZE = (480, 640, 3)


def _worker(fd, model):
    with socket.socket(fileno=fd) as channel, channel.makefile("rb") as stream:
        sys.path.insert(0, str(VISION))
        from ember_vision.yolo_utils import YoloDetector

        detector = YoloDetector(yolo_model=model, yolo_conf=.35, yolo_imgsz=640, yolo_device="cpu")
        if not detector.needs_rgb:
            raise ValueError("smoke 클래스가 없는 모델입니다.")
        print(f"[spot_smoke] YOLO 준비 완료 · {model}", flush=True)
        while True:
            raw = stream.read(480 * 640 * 3)
            if not raw:
                return
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(SIZE)
            boxes = detector._predict(np.ascontiguousarray(rgb[:, :, ::-1]))
            smoke = [row[:5] for row in boxes if int(row[5]) in detector.smoke_classes]
            channel.sendall(json.dumps(smoke, allow_nan=False).encode() + b"\n")


class SmokeView:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = self.channel = self.process = self.stream = None
        self.status = "YOLO 준비 중"
        self.started = False
        py = Path(os.environ.get("YOLO_PYTHON", "~/.venvs/fire-digger-yolo/bin/python")).expanduser()
        default = VISION / "model.pt"
        model = Path(os.environ.get("YOLO_MODEL") or (default if default.is_file() else VISION / "best.pt")).expanduser()
        try:
            if not model.is_file():
                raise FileNotFoundError(model)
            # Kit의 Python·CUDA 라이브러리를 CPU 추론 환경으로 넘기지 않는다.
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith("PYTHON") and k not in ("LD_LIBRARY_PATH", "LD_PRELOAD")}
            env.update(YOLO_AUTOINSTALL="False", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                       CUDA_VISIBLE_DEVICES="", MKL_NUM_THREADS="2")
            self.channel, child = socket.socketpair()
            with child:
                self.process = subprocess.Popen(
                    [str(py), "-I", "-B", str(Path(__file__).resolve()), str(child.fileno()), str(model.resolve())],
                    pass_fds=(child.fileno(),), env=env)
            self.channel.settimeout(20.)
            self.stream = self.channel.makefile("rb")
        except OSError as err:
            self._disable(err)

    def _disable(self, err):
        self.status = "YOLO 연결 실패"
        print(f"[spot_smoke] {err} · 열화상만 유지", flush=True)
        self.close()

    def _predict(self, rgb):
        if rgb.shape != SIZE or rgb.dtype != np.uint8:
            raise ValueError(f"RGB 640×480 필요: {rgb.shape} {rgb.dtype}")
        self.channel.sendall(rgb.tobytes())
        line = self.stream.readline()
        if not line:
            raise RuntimeError("연기 추론 프로세스 종료")
        return json.loads(line)

    def submit(self, rgb):
        if self.process is None:
            return None
        if self.pending is not None:
            if not self.pending.done():
                return None
            try:
                self.pending.result()  # 이전 프레임은 오류만 확인하고 상자를 버린다.
                self.started = True
            except Exception as err:
                self._disable(err)
                return None
        self.pending = self.pool.submit(self._predict, rgb)
        return self.pending

    def overlay(self, image, future):
        """열 탐지와 동시에 시작한 해당 프레임의 결과만 왼쪽 RGB에 그린다."""
        import cv2
        if future is None:
            return self.status if self.process is None or not self.started else "YOLO 대기 중"
        try:
            boxes = future.result(timeout=.12 if self.started else .02)
        except TimeoutError:
            return "YOLO 대기 중" if self.started else self.status
        except Exception:
            return "YOLO 연결 실패"  # 다음 submit에서 메인 스레드가 정리한다.
        self.started = True
        panel = image[:, :image.shape[1]//3]
        h, w = panel.shape[:2]
        for x1, y1, x2, y2, confidence in boxes:
            x1, x2 = (min(w-1, max(0, round(x*w/640))) for x in (x1, x2))
            y1, y2 = (min(h-1, max(0, round(y*h/480))) for y in (y1, y2))
            color = (0, 225, 255, 255)
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2)
            org = (min(x1, w-90), max(13, y1-4))
            for ink, thickness in (((0, 0, 0, 255), 3), (color, 1)):
                cv2.putText(panel, f"smoke {confidence:.0%}", org, cv2.FONT_HERSHEY_SIMPLEX,
                            .43, ink, thickness, cv2.LINE_AA)
        score = f" (최고 {max(box[4] for box in boxes):.1%})" if boxes else ""
        return f"YOLO 연기 {len(boxes)}개{score}"

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        if self.channel is not None:
            try:
                self.channel.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.channel.close()
        if self.stream is not None:
            self.stream.close()
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=.3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None


if __name__ == "__main__":
    _worker(int(sys.argv[1]), sys.argv[2])
