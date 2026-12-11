"""Meta-World v3 reach tasks using the camera and expert-goal convention of JEPA-WMs."""

from contextlib import closing

import numpy as np

from src.evaluation.runner import Transition


_TASKS = {
    "mw-reach-wall": ("reach-wall-v3-goal-observable", "SawyerReachWallV3Policy"),
    "mw-reach": ("reach-v3-goal-observable", "SawyerReachV3Policy"),
}


def _make_env(env_id, seed):
    from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer
    from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE

    env = ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[env_id](seed=seed, render_mode="rgb_array")
    try:
        # JEPA-WMs 13cf1d9, evals/simu_env_planning/envs/metaworld.py.
        # The goal-observable constructor does not forward camera arguments.
        env.model.cam_pos[2] = [0.75, 0.075, 0.7]
        env.camera_name = "corner2"
        env.width = env.height = 224
        renderer = env.mujoco_renderer
        renderer.close()
        env.mujoco_renderer = MujocoRenderer(
            env.model, env.data, renderer.default_cam_config, width=224, height=224,
            camera_name="corner2", max_geom=renderer.max_geom,
        )
        env.seeded_rand_vec = True
        env._freeze_rand_vec = False
        env.seed(seed)
        return env
    except Exception:
        env.close()
        raise


def _observation(env, state):
    frame = env.render()
    if frame.shape != (224, 224, 3) or frame.dtype != np.uint8 or not frame.any():
        raise RuntimeError("Expected a nonblank 224 x 224 uint8 RGB frame from corner2")
    # Match the released simulator's vertical flip, then convert HWC to CHW.
    return {
        "visual": frame[::-1].transpose(2, 0, 1).copy(),
        "proprio": np.array(state[:4], dtype=np.float32, copy=True),
    }


class MetaWorldReach:
    """A goal image comes from a separate scripted rollout of the same seeded task."""

    def __init__(self, task):
        if task not in _TASKS:
            raise ValueError(f"Unknown reach task {task!r}")
        self.env_id, self.policy_name = _TASKS[task]
        self._env = None
        self.action_low = np.full(4, -1, dtype=np.float32)
        self.action_high = np.full(4, 1, dtype=np.float32)

    def _expert_goal(self, seed):
        from metaworld import policies

        with closing(_make_env(self.env_id, seed)) as expert:
            expert_state, _ = expert.reset()
            expert_initial = expert_state.copy()
            policy = getattr(policies, self.policy_name)()
            for _ in range(100):
                action = policy.get_action(expert_state)
                expert_state, _, terminated, truncated, _ = expert.step(action)
                if terminated or truncated:
                    break
            return expert_initial, _observation(expert, expert_state)

    def reset(self, seed):
        self.close()
        # Release the expert's viewer before creating the agent. Even after
        # close(), its destructor can invalidate the current GLFW context.
        expert_initial, goal = self._expert_goal(seed)
        agent = _make_env(self.env_id, seed)
        try:
            initial_state, _ = agent.reset()
            if not np.array_equal(initial_state, expert_initial):
                raise RuntimeError("Expert and agent reset to different physical states")
            # The released evaluator takes one zero-action warmup on the agent.
            state, *_ = agent.step(np.zeros_like(self.action_low))
            observation = _observation(agent, state)
            self.action_low = np.array(agent.action_space.low, dtype=np.float32, copy=True)
            self.action_high = np.array(agent.action_space.high, dtype=np.float32, copy=True)
            self._env = agent
            return observation, goal
        except Exception:
            agent.close()
            raise

    def reset_evidence(self):
        """Capture simulator state for paired open-loop replays."""
        data = self._env.data
        return {
            "qpos": data.qpos.copy(),
            "qvel": data.qvel.copy(),
            "mocap_pos": data.mocap_pos.copy(),
            "mocap_quat": data.mocap_quat.copy(),
            "target": self._env._target_pos.copy(),
        }

    def step(self, action):
        if self._env is None:
            raise RuntimeError("Reset the task before stepping")
        state, _, terminated, truncated, info = self._env.step(action)
        # Both reach-v3 reward implementations expose TCP-to-target metres under this key.
        return Transition(
            observation=_observation(self._env, state),
            success=bool(info["success"]),
            terminated=bool(terminated),
            truncated=bool(truncated),
            goal_distance=float(info["obj_to_target"]),
        )

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
