"""공개 Spot Vision v4.0.0을 SpotFlat 관측 순서로 변환하고 ONNX 출력과 대조한다.
Isaac Lab RayCaster로 몸체 주변의 높이 187개를 읽어 48개 관측 뒤에 붙인다.
학습과 평가 모두 같은 높이 센서와 하중 지지 보상을 사용한다.
"""
import hashlib
from pathlib import Path

INPUTS = 235
HIDDEN = [512, 256, 128]
SHA256 = "d669cf7f08447ea3dca2d8a316ce38a72a720ac370d6e2800f7c15be5e2e7cda"
SOURCE = "https://raw.githubusercontent.com/felipemohr/IsaacLab-Quadruped-Tasks/v4.0.0/models/spot_vision/exported/policy.onnx"


def convert(folder):
    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator
    import torch
    from urllib.request import urlopen

    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "policy.onnx"
    if source.exists():
        data = source.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"공개 Spot Vision 가중치 해시 불일치: {source}")
    if not source.exists():
        source.write_bytes(data)
    model = onnx.load(source)
    onnx.checker.check_model(model)
    params = {item.name: torch.from_numpy(onnx.numpy_helper.to_array(item).copy())
              for item in model.graph.initializer}

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            for n, m in zip([INPUTS] + HIDDEN, HIDDEN + [12]):
                layers.extend([torch.nn.Linear(n, m), torch.nn.ELU()])
            self.actor = torch.nn.Sequential(*layers[:-1])

        def forward(self, obs):
            return self.actor(torch.cat((obs[:, 9:12], obs[:, :9], obs[:, 12:]), dim=1))

    net = Adapter().eval()
    net.load_state_dict(params, strict=True)
    policy = torch.jit.trace(net, torch.zeros(1, INPUTS))
    x = np.random.default_rng(116).normal(size=(32, INPUTS)).astype(np.float32)
    x[0] = 0.
    x[1, 48:] = 0.
    public = np.concatenate([x[:, 9:12], x[:, :9], x[:, 12:]], axis=1)
    ref = ReferenceEvaluator(model)
    expected = np.concatenate([ref.run(None, {"obs": row[None]})[0] for row in public])
    with torch.inference_mode():
        result = policy(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(result, expected, atol=5e-5, rtol=1e-5)
    policy.save(str(folder / "spot_vision.pt"))
    print(f"[Vision ONNX 대조 통과] 최대 차이 {abs(result - expected).max():.3g}")


def configure_vision(cfg):
    import isaaclab.envs.mdp as mdp
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg
    from isaaclab.sensors import RayCasterCfg, patterns

    cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body", update_period=0.1,
        offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 20.)), ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0], ordering="xy"),
        mesh_prim_paths=["/World/ground"], debug_vis=False)
    cfg.observations.policy.height_map = ObservationTermCfg(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.5},
        clip=(-1., 1.))


def check_vision(base):
    import torch

    manager = base.observation_manager
    order = ["base_lin_vel", "base_ang_vel", "projected_gravity", "velocity_commands",
             "joint_pos", "joint_vel", "actions", "height_map"]
    if list(manager.active_terms["policy"]) != order or manager.group_obs_dim["policy"] != (INPUTS,):
        raise RuntimeError(f"Vision 관측 구성 불일치: {manager}")
    hits = base.scene.sensors["height_scanner"].data.ray_hits_w
    if hits.shape != (base.num_envs, 187, 3) or not torch.isfinite(hits).all():
        raise RuntimeError("높이 센서의 교차점 187개를 확인하세요.")
    print("[Vision] 관측 235개, 높이 센서 187개 확인", flush=True)


if __name__ == "__main__":
    import sys
    convert(Path(sys.argv[1]))
