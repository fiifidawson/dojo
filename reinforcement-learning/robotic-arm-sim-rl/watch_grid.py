"""Watch several stages of training side by side in one window.

    python watch_grid.py                      # up to 4 stages, spread from the first save to the newest
    python watch_grid.py --stages 0 100 500   # choose the training episodes to compare
    python watch_grid.py --tiles 9            # more videos

Each stage is recorded once as a short video in tmp/td3/history, then the videos play together in a loop.
Press q or Esc, or close the window, to stop. Safe to run while main.py is training.
"""
import argparse
import itertools
import math
import multiprocessing
import os
import time
import warnings

import cv2
import numpy as np

from snapshots import SNAPSHOT_DIR, list_snapshots

warnings.filterwarnings("ignore")

WINDOW = "Training stages"
WIDTH, HEIGHT = 960, 720  # size of each video; larger is sharper but slower to record
MAX_WINDOW = 1440, 1080  # the videos are shrunk to fit inside this when played together
CONTROL_FREQ = 20
RECORD_EVERY = 1  # record every step; 2 halves the recording time but looks choppier
FPS = CONTROL_FREQ / RECORD_EVERY


def pick_stages(tiles, wanted):
    """Return the training episodes to show, oldest first unless the user chose them."""
    available = list(list_snapshots())
    if not available:
        raise SystemExit("No snapshots yet. Start main.py first.")
    if wanted:
        missing = [episode for episode in wanted if episode not in available]
        if missing:
            raise SystemExit(f"No snapshot for {missing}. Available: {available}")
        return wanted
    # Evenly spaced, always including the first and the newest.
    spots = np.linspace(0, len(available) - 1, min(tiles, len(available)))
    return [available[round(spot)] for spot in spots]


def annotate(frame, episode, score, opened):
    scale = WIDTH / 480  # keep the label readable at any video size
    size, baseline, thick = 0.6 * scale, int(22 * scale), max(1, round(scale))
    cv2.rectangle(frame, (0, 0), (WIDTH, int(32 * scale)), (30, 30, 30), -1)
    cv2.putText(frame, f"After episode {episode}   score {score:.1f}", (int(10 * scale), baseline),
                cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick, cv2.LINE_AA)
    if opened:
        cv2.putText(frame, "DOOR OPEN", (WIDTH - int(125 * scale), baseline),
                    cv2.FONT_HERSHEY_SIMPLEX, size, (90, 220, 90), thick + 1, cv2.LINE_AA)


def video_path(episode, camera):
    return os.path.join(SNAPSHOT_DIR, f"ep{episode:06d}_{camera}_{WIDTH}x{HEIGHT}_{FPS:.0f}fps.mp4")


def record(episodes, camera):
    """Record one attempt for each stage. Runs in its own process, so its memory is freed afterwards."""
    import torch as T
    import robosuite as suite
    from robosuite.wrappers import GymWrapper
    from watch import load_actor

    # Keep these settings the same as main.py, apart from the rendering options.
    env = GymWrapper(suite.make(
        "Door",
        robots=["Panda"],
        has_renderer=False,
        has_offscreen_renderer=True,
        hard_reset=False,
        use_camera_obs=False,
        horizon=300,
        reward_shaping=True,
        control_freq=CONTROL_FREQ,
        seed=0,
    ))
    random_state = env.unwrapped.rng.bit_generator.state
    snapshots = list_snapshots()

    for episode in episodes:
        print(f"Recording episode {episode}...", flush=True)
        actor = load_actor(env, snapshots[episode])
        video = video_path(episode, camera)
        partial = video.replace(".mp4", f".part{os.getpid()}.mp4")
        writer = cv2.VideoWriter(partial, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        if not writer.isOpened():
            raise SystemExit(f"OpenCV could not write {partial}")

        # Every stage gets the same door position, so the comparison is fair.
        env.unwrapped.rng.bit_generator.state = random_state
        observation, _ = env.reset()
        score, opened, done = 0, False, False
        for step in itertools.count(1):
            with T.no_grad():
                action = actor(T.tensor(observation, dtype=T.float).to(actor.device)).cpu().numpy()
            observation, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            score += reward
            opened = opened or bool(env.unwrapped._check_success())
            if step % RECORD_EVERY == 0 or done:
                frame = env.unwrapped.sim.render(width=WIDTH, height=HEIGHT, camera_name=camera)
                frame = cv2.cvtColor(frame[::-1], cv2.COLOR_RGB2BGR)  # MuJoCo images are upside down
                annotate(frame, episode, score, opened)
                writer.write(frame)
            if done:
                break
        writer.release()
        try:
            os.replace(partial, video)
        except PermissionError:  # another viewer recorded it too, and is playing it right now
            os.remove(partial)
        print(f"  score {score:.1f}, door {'opened' if opened else 'not opened'}", flush=True)


def get_videos(episodes, camera):
    """Return the video for each stage, first recording any that are missing or out of date."""
    snapshots = list_snapshots()
    missing = []
    for episode in episodes:
        video = video_path(episode, camera)
        if not os.path.exists(video) or os.path.getmtime(video) < os.path.getmtime(snapshots[episode]):
            missing.append(episode)
    if missing:
        recorder = multiprocessing.Process(target=record, args=(missing, camera), daemon=True)
        recorder.start()
        while recorder.is_alive():
            cv2.waitKey(50)  # keeps an open window responsive while recording
            time.sleep(0.05)
        if recorder.exitcode != 0:
            raise SystemExit("Recording failed, see the error above.")
    return [video_path(episode, camera) for episode in episodes]


def layout(count):
    """Return the number of columns, and the size to show each video at, for this many videos."""
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    shrink = min(1, MAX_WINDOW[0] / (columns * WIDTH), MAX_WINDOW[1] / (rows * HEIGHT))
    return columns, (int(WIDTH * shrink), int(HEIGHT * shrink))


def show(frames):
    """Put the frames into one window. Return False once the user has asked to stop."""
    columns, size = layout(len(frames))
    if size != (WIDTH, HEIGHT):
        frames = [cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in frames]
    frames = frames + [np.zeros_like(frames[0])] * (-len(frames) % columns)
    rows = [np.hstack(frames[i:i + columns]) for i in range(0, len(frames), columns)]
    cv2.imshow(WINDOW, np.vstack(rows))
    return cv2.waitKey(1) & 0xFF not in (ord("q"), 27) and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1


def play(videos):
    """Play the videos together once, at real speed. Return False once the user has asked to stop."""
    players = [cv2.VideoCapture(video) for video in videos]
    frames = [None] * len(players)
    next_frame = time.time()
    try:
        while True:
            reads = [player.read() for player in players]
            if not any(ok for ok, _ in reads):
                break
            frames = [new if ok else old for (ok, new), old in zip(reads, frames)]
            if not show(frames):
                return False
            next_frame += 1 / FPS
            while time.time() - next_frame > 1 / FPS:  # too slow: skip frames to stay at real speed
                if not any([player.grab() for player in players]):
                    break
                next_frame += 1 / FPS
            time.sleep(max(0, next_frame - time.time()))
    finally:
        for player in players:
            player.release()
    for _ in range(int(FPS)):  # hold the last frame for a second
        if not show(frames):
            return False
        time.sleep(1 / FPS)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiles", type=int, default=4)
    parser.add_argument("--stages", type=int, nargs="+", help="training episodes to compare")
    parser.add_argument("--camera", default="sideview", help="e.g. sideview, frontview, agentview, birdview")
    parser.add_argument("--rounds", type=int, default=None, help="default: until the window is closed")
    args = parser.parse_args()

    window_created = False
    for _ in itertools.count() if args.rounds is None else range(args.rounds):
        # Look again each round, so new saves show up while training runs.
        videos = get_videos(pick_stages(args.tiles, args.stages), args.camera)
        if not window_created:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            columns, (width, height) = layout(len(videos))
            cv2.resizeWindow(WINDOW, columns * width, math.ceil(len(videos) / columns) * height)
            window_created = True
        if not play(videos):
            break

    cv2.destroyAllWindows()
