"""Spot 체크포인트를 PostFire 고정 명령 시험으로 재생해 MP4를 저장한다.
spot_evaluation의 고정 출발 자세와 Isaac Lab Play의 첫 종료 조건을 사용한다.
연속 시험의 초기화와 재생에 같은 추론 모드를 적용하고 실패한 시험의 예외를 남긴다.
선택한 접촉 시험에서는 다리 접촉 뒤 최대 1초간 관찰하고 링크 자세·힘과 PhysX 접촉점을 기록한다.
"""

import json
import math
import re
import traceback
from datetime import datetime
from pathlib import Path


def recording_checkpoints(source, every=None):
    """단일 체크포인트 또는 실행 폴더의 모델을 반복 번호순으로 고른다."""
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"체크포인트 또는 실행 폴더가 없습니다: {source}")

    models = {}
    for file in source.glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", file.name)
        if match and file.is_file():
            models[int(match[1]) + 1] = file
    if not models:
        raise FileNotFoundError(f"체크포인트가 없습니다: {source}")

    manifest = source / "training.json"
    if not manifest.is_file():
        manifest = source / "run_status.json"
    meta = json.loads(manifest.read_text()) if manifest.is_file() else {}
    if every is not None:
        start, final = meta["start"], meta["final"]
        if final not in models:
            raise FileNotFoundError(source / f"model_{final - 1}.pt")
        models = {step: path for step, path in models.items() if step == final or (step - start) % every == 0}
    paths = [path for _, path in sorted(models.items())]
    if meta.get("resume"):
        parent = Path(meta["resume"])
        if parent.is_file() and parent not in paths:
            paths.insert(0, parent)
    return paths


def capture_frame(base, offset):
    x, y, z = base.scene["robot"].data.root_pos_w[0].tolist()
    dx, dy = offset
    base.sim.set_camera_view((x + dx, y + dy, z + 0.85), (x, y, z - 0.15), base.cfg.viewer.cam_prim_path)
    return base.render()


def record_clip(env, policy, commands, case, seed, seconds, path, app, trace=None):
    import imageio.v2 as imageio
    import torch
    from spot_evaluation import REASONS

    base = env.unwrapped
    # 직전 스텝에서 생성된 추론 텐서를 Isaac Lab이 리셋 도중 제자리 갱신한다.
    with torch.inference_mode():
        base.reset(seed=seed)
        base.command_manager.get_command("base_velocity").copy_(commands)
        obs = env.get_observations()
    yaw = case["yaw"]
    offset = (-1.45 * math.cos(yaw) - 2.25 * math.sin(yaw), -1.45 * math.sin(yaw) + 2.25 * math.cos(yaw))
    stride = 2
    fps = 1 / (stride * base.step_dt)
    limit = min(max(1, round(seconds / base.step_dt)), base.max_episode_length)
    temporary = path.with_suffix(".part.mp4")
    reason = "clip_limit"

    try:
        with imageio.get_writer(str(temporary), fps=fps, codec="libx264", pixelformat="yuv420p",
                                macro_block_size=2) as writer:
            # 오프스크린 RGB 버퍼가 처음 채워질 때까지 물리를 진행하지 않는다.
            for _ in range(30):
                frame = capture_frame(base, offset)
                if frame.any():
                    writer.append_data(frame)
                    break
            else:
                raise RuntimeError("녹화 카메라에서 RGB 프레임을 받지 못했습니다.")

            def save_terminal_frame():
                nonlocal reason
                if trace is not None:
                    trace.sample()
                reason = next((name for name in reversed(REASONS) if base.termination_manager.get_term(name)[0]),
                              "terminated")
                frame = capture_frame(base, offset)
                # 리셋 전 자세를 잠시 유지해 접촉·추락 순간을 확인할 수 있게 한다.
                for _ in range(max(1, round(fps * 0.6))):
                    writer.append_data(frame)

            base.fd_video_terminal = save_terminal_frame
            with torch.inference_mode():
                for step in range(1, limit + 1):
                    if not app.is_running():
                        raise InterruptedError("영상 녹화 도중 시뮬레이터가 종료되었습니다.")
                    obs, _, done, _ = env.step(policy(obs))
                    if done[0]:
                        break
                    if trace is not None:
                        trace.sample()
                    if step % stride == 0:
                        writer.append_data(capture_frame(base, offset))
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"MP4 영상 생성에 실패했습니다: {path}")
        temporary.replace(path)
    finally:
        base.fd_video_terminal = None
        temporary.unlink(missing_ok=True)
    return {"end": reason, "sim_seconds": round(step * base.step_dt, 3)}


def record_contact_clip(env, policy, commands, case, seed, seconds, path, app, surfaces):
    from omni.physx import get_physx_simulation_interface
    from spot_contact_replay import ContactReplay, ContactTrace
    from spot_terrain_evaluation import ContactDiagnostics

    base = env.unwrapped
    setting = "/physics/disableContactProcessing"
    previous = base.sim.carb_settings.get(setting)
    replay = ContactReplay(base, surfaces)
    trace = ContactTrace(base)
    meter = ContactDiagnostics(base)
    subscription = None
    try:
        base.sim.carb_settings.set_bool(setting, False)
        subscription = get_physx_simulation_interface().subscribe_contact_report_events(replay.on_contact)
        base.fd_contact_diagnostics = meter
        result = record_clip(env, policy, commands, case, seed, seconds, path, app, trace)
    finally:
        base.fd_contact_diagnostics = None
        del subscription
        base.sim.carb_settings.set_bool(setting, previous)
    result.update(replay.report(case, result, meter))
    trace.save(path.with_suffix(".npz"))
    result["trace"] = path.with_suffix(".npz").name
    for link in result["links"]:
        print(f"[접촉] {link['first_s']:.2f}초 {link['link']} → {', '.join(link['surfaces'])}", flush=True)
    return result


def record_checkpoints(source, seed, device, seconds, app, every=None, contact_trials=None, trials=100):
    import gymnasium as gym
    import torch
    from isaaclab.managers import DatasetExportMode, RecorderTerm, RecorderTermCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    from fire_digger_rl import TASK_PLAY
    from fire_digger_rl.postfire_env_cfg import WORLD_DIR
    from spot_evaluation import prepare_trials, reset_trial, scenarios

    class TerminalFrame(RecorderTerm):
        def record_pre_reset(self, env_ids):
            capture = getattr(self._env, "fd_video_terminal", None)
            if capture is not None:
                capture()
            return None, None

    checkpoints = recording_checkpoints(source, every)
    directory = source if source.is_dir() else source.parent
    out = directory / "videos" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    points = json.loads((Path(WORLD_DIR) / "spawn_points.json").read_text())["points"]
    if contact_trials:
        from spot_contact_replay import approach_cases, load_surfaces, select_cases
        from spot_terrain_evaluation import diagnostic_contact

        available = scenarios(points, trials, seed)
        if any(key.startswith("target:") for key in contact_trials):
            world = json.loads((Path(WORLD_DIR) / "world_gt.json").read_text())
            available.extend(approach_cases(points, world, contact_trials))
        cases = select_cases(available, contact_trials)
        surfaces = load_surfaces(WORLD_DIR)
    else:
        cases = [scenarios(points, 1, seed)[-1]]

    cfg = parse_env_cfg(TASK_PLAY, device=device, num_envs=1)
    cfg.seed = seed
    if contact_trials:
        cfg.episode_length_s = 20.0
        cfg.terminations.body_contact.func = diagnostic_contact
    cfg.viewer.resolution = (960, 544)
    cfg.events.reset_base.func = reset_trial
    cfg.events.reset_base.params = {}
    cfg.commands.base_velocity.resampling_time_range = (25.0, 25.0)
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    cfg.commands.base_velocity.debug_vis = False
    cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_NONE
    cfg.recorders.terminal_frame = RecorderTermCfg(class_type=TerminalFrame)
    agent = load_cfg_from_registry(TASK_PLAY, "rsl_rl_cfg_entry_point")
    raw = gym.make(TASK_PLAY, cfg=cfg, render_mode="rgb_array")
    index = {"seed": seed, "world_dir": str(WORLD_DIR), "videos": []}
    if contact_trials:
        index.update(eval_trials=trials, mode="contact_diagnostic", requested_trials=contact_trials)
    else:
        index["case"] = cases[0]
    try:
        base = raw.unwrapped
        prepare_trials(base, [cases[0]], WORLD_DIR)
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=base.device)
        for checkpoint in checkpoints:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            runner.alg.policy.load_state_dict(state["model_state_dict"])
            policy = runner.get_inference_policy(device=base.device)
            for case in cases:
                print(f"[영상 시작] {checkpoint.name} {case['band']}:{case['trial']}", flush=True)
                commands = prepare_trials(base, [case], WORLD_DIR)
                suffix = f"_band{case['band']}_trial{case['trial']}" if contact_trials else ""
                path = out / f"{checkpoint.stem}{suffix}.mp4"
                if contact_trials:
                    result = record_contact_clip(env, policy, commands, case, seed, seconds, path, app, surfaces)
                else:
                    result = record_clip(env, policy, commands, case, seed, seconds, path, app)
                index["videos"].append(dict(file=path.name, checkpoint=str(checkpoint), case=case, **result))
                (out / "videos.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[영상 저장] {path} ({result['end']}, {result['sim_seconds']:g}초)", flush=True)
        print(f"[영상 완료] {out}", flush=True)
    except Exception:
        # Kit의 빠른 종료가 Python 예외 출력을 생략할 수 있으므로 종료 전에 기록한다.
        detail = traceback.format_exc()
        print(f"[영상 오류] {out}\n{detail}", flush=True)
        try:
            (out / "error.log").write_text(detail, encoding="utf-8")
        except OSError as error:
            print(f"[영상 오류] 로그 저장 실패: {error}", flush=True)
        raise
    finally:
        base = raw.unwrapped
        try:
            if hasattr(base, "_rgb_annotator"):
                base._rgb_annotator.detach([base._render_product])
                base._render_product.destroy()
        finally:
            raw.close()
