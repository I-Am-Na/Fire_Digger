"""MuJoCo 학습 반복을 Spot 모니터와 Isaac Lab이 공유하는 TensorBoard 태그로 기록한다.
spot_run_status.RunStatus로 진행 상태를, spot_ppo_metrics로 정책 지표를 전달한다.
학습 주 프로세스에서만 사용하며 시뮬레이터나 정책을 로드하지 않는다.
"""

import json
from pathlib import Path
import sys
import time

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

HERE = Path(__file__).resolve().parent
if not __package__ or "." not in __package__:
    sys.path.insert(0, str(HERE.parent / "rl"))
    from spot_run_status import RunStatus
    from spot_ppo_metrics import TAGS, batch_metrics
else:
    from ..rl.spot_run_status import RunStatus
    from ..rl.spot_ppo_metrics import TAGS, batch_metrics

__all__ = ["TrainingLog", "batch_metrics"]


class TrainingLog:
    """반복 번호는 0부터 시작한다. 재개할 때 새 폴더와 누적 start를 사용한다."""

    def __init__(self, name, *, iterations, num_envs, seed, root=HERE / "results",
                 start=0, resume=None, warmup=0):
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("실행 이름은 폴더 이름 하나여야 합니다.")
        if iterations < 1 or num_envs < 1 or start < 0 or not 0 <= warmup <= iterations:
            raise ValueError("반복·환경 수와 시작·예열 구간을 확인하세요.")
        self.directory = Path(root).expanduser() / name
        self.directory.mkdir(parents=True, exist_ok=False)
        self.writer = EventFileWriter(str(self.directory), flush_secs=1)
        self.status = RunStatus()
        self.status.begin(self.directory, start=start, iterations=iterations, num_envs=num_envs,
                          seed=seed, warmup=warmup, resume=str(resume) if resume else None)
        self.next_step = start
        self.end = start + iterations
        self.ppo_start = start + warmup
        self.actor_delta = None

    def write(self, step, *, fps, reward=None, length=None, error_xy=None, error_yaw=None,
              stage=None, slope=None, rewards=None, terminations=None, extra=None, ppo=None):
        """완료한 반복당 한 번 호출한다. 미측정 항목은 생략하고 종료 비율은 0~1로 전달한다."""
        if step != self.next_step or step >= self.end:
            raise ValueError(f"기대하는 누적 반복 인덱스 {self.next_step}, 받은 값 {step}")
        values = {
            "Perf/total_fps": fps, "Train/mean_reward": reward,
            "Train/mean_episode_length": length, "Metrics/base_velocity/error_vel_xy": error_xy,
            "Metrics/base_velocity/error_vel_yaw": error_yaw,
            "Curriculum/stage/stage": stage, "Curriculum/stage/max_slope_deg": slope,
        }
        for key, value in (terminations or {}).items():
            if not 0 <= value <= 1:
                raise ValueError(f"{key} 종료 비율은 0~1 범위입니다.")
            values[f"Episode_Termination/{key}"] = value
        for key, value in (rewards or {}).items():
            values[f"Episode_Reward/{key}"] = value
        for key, value in (ppo or {}).items():
            if key not in TAGS or key == "reward":
                raise ValueError(f"알 수 없는 PPO 지표 {key}")
            values[TAGS[key][1]] = value
        values.update(extra or {})
        summary = Summary(value=[Summary.Value(tag=k, simple_value=float(v))
                                 for k, v in values.items() if v is not None])
        self.writer.add_event(Event(wall_time=time.time(), step=step, summary=summary))
        self.writer.flush()
        self.next_step += 1
        self.status.update("warmup" if step < self.ppo_start else "training")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.writer.close()
        if exc_type is KeyboardInterrupt or (exc is None and self.next_step < self.end):
            self.status.update("interrupted")
        elif exc is not None:
            self.status.update("failed", error=f"{exc_type.__name__}: {exc}"[:500])
        else:
            record = {"start": self.status.data["start"], "final": self.next_step,
                      "resume": self.status.data["resume"], "actor_delta": self.actor_delta}
            (self.directory / "training.json").write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
            self.status.update("completed")
