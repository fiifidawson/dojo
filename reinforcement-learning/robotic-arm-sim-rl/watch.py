"""Watch the latest saved actor control the robot. Safe to run while main.py is training.

    python watch.py                 # keep playing until the window is closed
    python watch.py --episodes 3    # play 3 episodes, then exit
"""
import argparse
import itertools
import os
import time
import warnings

import torch as T
import robosuite as suite
from robosuite.wrappers import GymWrapper

from network import ActorNetwork

warnings.filterwarnings("ignore")

CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp", "td3", "actor_td3")
CONTROL_FREQ = 20


def load_actor(env, checkpoint=CHECKPOINT):
    """Build an actor whose layer sizes match the checkpoint, and load its weights."""
    weights = T.load(checkpoint, map_location="cpu")
    actor = ActorNetwork(
        input_dims=env.observation_space.shape,
        fc1_dims=weights["fc1.weight"].shape[0],
        fc2_dims=weights["fc2.weight"].shape[0],
        n_actions=env.action_space.shape[0],
    )
    actor.load_state_dict(weights)
    actor.eval()
    return actor


def reset_env(env, base_env):
    """Reset without closing the window (robosuite reopens it on every reset otherwise)."""
    viewer, base_env.viewer = base_env.viewer, None
    observation, _ = env.reset()
    if viewer is not None:
        base_env.viewer = viewer
    return observation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=None, help="default: until the window is closed")
    parser.add_argument("--camera", default="sideview", help="e.g. sideview, frontview, agentview, birdview")
    args = parser.parse_args()

    if not os.path.exists(CHECKPOINT):
        raise SystemExit(f"No checkpoint at {CHECKPOINT} yet. Start main.py first.")

    # Keep these settings the same as main.py, apart from the rendering options.
    base_env = suite.make(
        "Door",
        robots=["Panda"],
        has_renderer=True,
        has_offscreen_renderer=False,
        render_camera=args.camera,
        use_camera_obs=False,
        horizon=300,
        reward_shaping=True,
        control_freq=CONTROL_FREQ,
        hard_reset=False,  # reuse the simulation, so reset_env() can keep its window
    )
    env = GymWrapper(base_env)

    actor, loaded_mtime = None, None
    window_open = True
    episodes = itertools.count() if args.episodes is None else range(args.episodes)

    for episode in episodes:
        # Pick up a newer checkpoint if training has saved one since the last episode.
        mtime = os.path.getmtime(CHECKPOINT)
        if mtime != loaded_mtime:
            try:
                actor, loaded_mtime = load_actor(env), mtime
                print(f"Loaded checkpoint saved at {time.strftime('%H:%M:%S', time.localtime(mtime))}")
            except Exception as error:  # main.py may be halfway through writing the file
                if actor is None:
                    raise
                print(f"Could not read the new checkpoint, will retry next episode: {error}")

        observation = reset_env(env, base_env)
        done, opened, score = False, False, 0

        while not done:
            started = time.time()
            with T.no_grad():
                action = actor(T.tensor(observation, dtype=T.float).to(actor.device)).cpu().numpy()
            observation, reward, terminated, truncated, info = env.step(action)
            env.render()
            done = terminated or truncated
            opened = opened or bool(base_env._check_success())
            score += reward

            window = base_env.viewer.viewer
            if window is not None and not window.is_running():
                window_open = False
                break
            time.sleep(max(0, 1 / CONTROL_FREQ - (time.time() - started)))

        if not window_open:
            break
        print(f"Episode: {episode} Score: {score:.2f} Door opened: {opened}")

    env.close()
