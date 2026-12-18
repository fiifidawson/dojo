"""Numbered copies of the actor, so different stages of training can be compared later."""
import os
import re
import shutil

SNAPSHOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp", "td3", "history")


def list_snapshots():
    """Return {episode: path} for every saved snapshot, oldest first."""
    if not os.path.isdir(SNAPSHOT_DIR):
        return {}
    found = {}
    for name in os.listdir(SNAPSHOT_DIR):
        match = re.fullmatch(r"actor_ep(\d+)_td3", name)
        if match:
            found[int(match.group(1))] = os.path.join(SNAPSHOT_DIR, name)
    return dict(sorted(found.items()))


def latest_episode():
    """Episode of the newest snapshot, or 0 if there are none."""
    return max(list_snapshots(), default=0)


def save_snapshot(actor_checkpoint, episode):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    path = os.path.join(SNAPSHOT_DIR, f"actor_ep{episode:06d}_td3")
    shutil.copyfile(actor_checkpoint, path + ".part")
    os.replace(path + ".part", path)  # a viewer never sees a half-written file
