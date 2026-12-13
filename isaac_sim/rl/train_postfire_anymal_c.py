"""PostFire Spot의 ANYmal-C 참고 보상으로 별도 실험을 실행한다.
train_postfire의 CLI·PPO·자동 평가를 재사용하고 학습 태스크를 지정한다.
비교 평가에는 기존 Spot Play 태스크와 동일한 종료 조건을 사용한다.
"""

import train_postfire

# train_postfire가 AppLauncher를 초기화한 뒤 Isaac Lab 태스크를 등록한다.
import gymnasium as gym

TASK = "FireDigger-Velocity-PostFire-Spot-AnymalC-v0"


def main():
    status = train_postfire.RunStatus()
    try:
        base_task = gym.spec(train_postfire.TASK)
        gym.register(
            id=TASK,
            entry_point=base_task.entry_point,
            disable_env_checker=base_task.disable_env_checker,
            kwargs={
                **base_task.kwargs,
                "env_cfg_entry_point": (
                    "fire_digger_rl.postfire_anymal_c_env_cfg:SpotPostFireAnymalCEnvCfg"
                ),
            },
        )
        train_postfire.TASK = TASK
        if not train_postfire.args_cli.run_name:
            train_postfire.args_cli.run_name = "anymal_c"
        print(f"[INFO] 학습 태스크: {TASK}", flush=True)
        train_postfire.main(status)
        status.update("completed")
    except KeyboardInterrupt:
        status.update("interrupted")
        raise
    except Exception as error:
        status.update("failed", error=f"{type(error).__name__}: {error}"[:500])
        raise
    finally:
        train_postfire.simulation_app.close()


if __name__ == "__main__":
    main()
