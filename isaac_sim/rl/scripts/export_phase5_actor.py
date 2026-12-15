"""커리큘럼 5단계 체크포인트의 235차원 보행 Actor만 TorchScript로 저장한다.
curriculum_train의 평가 모델을 사용하고 학습 모델의 결정적 출력과 재로딩 결과를 대조한다.
Isaac Sim 앱 없이 CPU에서 실행하며 원본 체크포인트를 보존한다.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from curriculum_train import ActorCritic, build_actor

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
SOURCE = CHECKPOINTS / "curriculum_phase5_best.pt"
OUTPUT = CHECKPOINTS / "curriculum_phase5_actor_235.pt"


@torch.inference_mode()
def main():
    checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=True)
    if checkpoint["phase"] != 5:
        raise ValueError("5단계 체크포인트가 아닙니다.")
    state = checkpoint["model_state_dict"]
    actor = build_actor("cpu")
    actor.load_state_dict({k.removeprefix("actor."): v for k, v in state.items() if k.startswith("actor.")})
    reference = ActorCritic.build("cpu").eval()
    reference.load_state_dict(state)
    inputs = torch.randn(128, 235, generator=torch.Generator().manual_seed(116))
    inputs[0].zero_()
    inputs[:, 48:].clamp_(-1, 1)
    with TemporaryDirectory(dir=CHECKPOINTS) as folder:
        temp = Path(folder) / OUTPUT.name
        torch.jit.script(actor).save(str(temp))
        loaded = torch.jit.load(str(temp), map_location="cpu").eval()
        for batch in (inputs[:1], inputs):
            expected = reference.dist(batch).mean
            actual = loaded(batch)
            if actual.shape != (len(batch), 12) or not torch.isfinite(actual).all():
                raise ValueError("Actor 출력 오류")
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            print(f"입력 {len(batch)}건 최대 절대 오차 {(expected - actual).abs().max().item():.3g}")
        temp.replace(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
