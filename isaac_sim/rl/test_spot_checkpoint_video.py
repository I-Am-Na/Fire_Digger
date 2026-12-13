"""Isaac Sim 앱 없이 Spot 영상 대상 선택과 MP4 출력을 검증한다.
spot_checkpoint_video에 모의 Play 환경과 리셋 직전 콜백을 넘긴다.
실제 imageio-ffmpeg로 인코딩한 영상을 임시 폴더에서 다시 읽는다.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import imageio.v2 as imageio
import numpy as np
import torch

from spot_checkpoint_video import record_clip, recording_checkpoints


class CheckpointVideoTest(unittest.TestCase):
    def test_automatic_clips_include_resume_interval_and_off_interval_final(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            resume = root / "model_499.pt"
            resume.touch()
            run = root / "rough"
            run.mkdir()
            for i in (500, 509, 519, 526):
                (run / f"model_{i}.pt").touch()
            (run / "training.json").write_text(json.dumps(dict(start=500, final=527, resume=str(resume))))
            self.assertEqual([p.name for p in recording_checkpoints(run, every=10)],
                             ["model_499.pt", "model_509.pt", "model_519.pt", "model_526.pt"])
            self.assertEqual([p.name for p in recording_checkpoints(run)],
                             ["model_499.pt", "model_500.pt", "model_509.pt", "model_519.pt", "model_526.pt"])
            self.assertEqual(recording_checkpoints(resume), [resume])

    def test_interrupted_run_uses_status_to_find_start_model(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            resume = root / "model_499.pt"
            resume.touch()
            run = root / "rough"
            run.mkdir()
            saved = run / "model_509.pt"
            saved.touch()
            (run / "run_status.json").write_text(json.dumps(dict(resume=str(resume), phase="interrupted")))
            self.assertEqual(recording_checkpoints(run), [resume, saved])

    def test_mp4_keeps_terminal_frame_instead_of_reset_frame(self):
        command = torch.zeros(1, 3)
        color = [0, 180, 0]
        base = SimpleNamespace(step_dt=0.02, max_episode_length=1000,
                               scene={"robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(1, 3)))},
                               sim=SimpleNamespace(set_camera_view=lambda *args: None),
                               cfg=SimpleNamespace(viewer=SimpleNamespace(cam_prim_path="/Camera")),
                               command_manager=SimpleNamespace(get_command=lambda name: command),
                               termination_manager=SimpleNamespace(get_term=lambda name: [name == "body_contact"]),
                               reset=lambda seed: None, render=lambda: np.full((32, 48, 3), color, dtype=np.uint8))

        def step(_actions):
            color[:] = [180, 0, 0]
            base.fd_video_terminal()
            color[:] = [0, 0, 180]
            return None, None, [True], None

        env = SimpleNamespace(unwrapped=base, get_observations=lambda: None, step=step)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model_509.mp4"
            result = record_clip(env, lambda obs: None, torch.tensor([[0.4, 0, 0]]), {"yaw": 0.0}, 116,
                                 8.0, path, SimpleNamespace(is_running=lambda: True))
            self.assertEqual(result, {"end": "body_contact", "sim_seconds": 0.02})
            self.assertIsNone(base.fd_video_terminal)
            self.assertFalse(path.with_suffix(".part.mp4").exists())
            with imageio.get_reader(path) as reader:
                self.assertGreater(reader.get_data(0)[0, 0, 1], 150)
                self.assertGreater(reader.get_data(1)[0, 0, 0], 150)


if __name__ == "__main__":
    unittest.main()
