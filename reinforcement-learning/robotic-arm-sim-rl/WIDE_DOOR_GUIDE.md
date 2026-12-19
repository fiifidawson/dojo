# Teaching the robot to open the door wide

Your robot opens the door, but only to about 23 degrees. This guide takes it to 60 degrees. Each step has a goal, hints, a check, and a solution folded away for when you want it.

## Why it stops at 23 degrees

There are two separate reasons, and you need to fix both.

1. **The door physically can't go further.** Its hinge is limited to 0.4 radians (23 degrees) in robosuite's door model. Your robot is already pushing it to the stop.
2. **Nothing rewards going further.** robosuite pays the full 1.0 per step from 17 degrees onwards, so 18 degrees is worth exactly as much as 60.

Changing only the reward does nothing, because the door is still blocked. Changing only the hinge helps, but the robot has no reason to aim for wider.

## The plan

| Step | What you do | File |
|---|---|---|
| 1 | Back up the trained model | none |
| 2 | Make a door that can open wider | `wide_door.py` (new) |
| 3 | Reward wider angles | `wide_door.py` |
| 4 | Check the door and reward | `check_door.py` (new) |
| 5 | Measure the current model | `evaluate.py` (new) |
| 6 | Continue training | `main.py` |
| 7 | Watch the result | `watch.py`, `watch_grid.py` |

Angles in the simulator are in **radians**. To convert, use `np.radians(60)` and `np.degrees(1.05)`.

| Degrees | Radians | Meaning here |
|---|---|---|
| 17 | 0.3 | robosuite starts calling it "open" |
| 23 | 0.4 | The current physical stop |
| 55 | 0.96 | What we'll count as "wide open" in tests |
| 60 | 1.05 | The target, where the reward reaches its maximum |
| 90 | 1.57 | The new physical stop |

## Step 1: Back up your model

Training overwrites the files in `tmp\td3`. Git won't reliably save you here: `tmp/` is in `.gitignore`, so new models aren't added, and any that were committed may be an older version. Keep a copy of the model that works:

```
xcopy /E /I tmp\td3 tmp\td3_ajar_backup
```

**Check:** `tmp\td3_ajar_backup` contains six `_td3` files and a `history` folder.

## Step 2: Make a door that can open wider

**Goal:** create `wide_door.py` with a class `WideDoor` that behaves like robosuite's `Door`, but whose hinge can swing to 90 degrees.

Don't edit robosuite's own files. Reinstalling would erase the change, and it would affect every project that uses that environment. Make a subclass instead.

**Hints**

- Import the original with `from robosuite.environments.manipulation.door import Door`.
- Override `_setup_references`. robosuite calls it during every reset, once the simulation exists. Call `super()._setup_references()` first.
- The hinge's name is `self.door.joints[0]`. Turn it into an index with `self.sim.model.joint_name2id(...)`.
- The limits are in `self.sim.model.jnt_range[index]`, as `[lowest, highest]`.
- Add a `door_angle` property that returns `self.sim.data.qpos[self.hinge_qpos_addr]` as a float. You'll use it in several places.
- You don't need to register the class. robosuite registers it when the file is imported, so `import wide_door` is enough for `suite.make("WideDoor", ...)` to work.

<details>
<summary>Solution</summary>

```python
import numpy as np
from robosuite.environments.manipulation.door import Door

HINGE_LIMIT = 1.57   # radians (90 degrees): how far the door can physically swing
TARGET_ANGLE = 1.05  # radians (60 degrees): full reward from here on
OPEN_ANGLE = 0.3     # radians (17 degrees): where robosuite starts calling it "open"
WIDE_ANGLE = 0.96    # radians (55 degrees): what we count as "wide open" when testing


class WideDoor(Door):

    def _setup_references(self):
        super()._setup_references()
        hinge_id = self.sim.model.joint_name2id(self.door.joints[0])
        self.sim.model.jnt_range[hinge_id] = [0.0, HINGE_LIMIT]

    @property
    def door_angle(self):
        return float(self.sim.data.qpos[self.hinge_qpos_addr])
```

</details>

## Step 3: Reward wider angles

**Goal:** override `reward` so that every extra degree up to 60 pays a little more.

| Door angle | Reward per step |
|---|---|
| Up to 17 degrees | The original reward: 0 to 0.5 for reaching and turning the handle |
| 17 to 60 degrees | Rises steadily from 0.5 to 1.0 |
| Over 60 degrees | 1.0 |

Three design choices matter here, and they apply to any reward you write:

- **Progress never lowers the reward.** The original reward gives at most 0.5 before the door opens, so the new part starts at 0.5. If it started at 0, the robot would be punished for opening the door.
- **It rises gradually.** A single bonus at 60 degrees would give no hint about which direction is better until the robot got there by luck.
- **The maximum stays at 1.0.** Your critics already learned values on that scale, so they have less to relearn.

**Hints**

- The method is `def reward(self, action=None)`.
- Below the open angle, return `super().reward(action)`.
- Above it, work out progress as a number from 0 to 1: how far you are between `OPEN_ANGLE` and `TARGET_ANGLE`. `np.clip(value, 0.0, 1.0)` keeps it in range.

<details>
<summary>Solution (add inside the WideDoor class)</summary>

```python
    def reward(self, action=None):
        if self.door_angle <= OPEN_ANGLE:
            return super().reward(action)  # reaching + turning the handle, 0 to 0.5
        progress = (self.door_angle - OPEN_ANGLE) / (TARGET_ANGLE - OPEN_ANGLE)
        return 0.5 + 0.5 * np.clip(progress, 0.0, 1.0)
```

</details>

## Step 4: Check the door before training

A mistake in the reward can waste hours of training without showing any error, so test it directly first.

**Goal:** write `check_door.py`, which prints the hinge limit after two resets, then places the door at several angles and prints the reward for each.

**Hints**

- Make the environment with `suite.make("WideDoor", ...)` and don't wrap it in `GymWrapper`.
- Set the angle with `env.sim.data.qpos[env.hinge_qpos_addr] = np.radians(40)`, then call `env.sim.forward()` so the simulator catches up.

<details>
<summary>Solution</summary>

```python
import numpy as np
import robosuite as suite

import wide_door

env = suite.make("WideDoor", robots=["Panda"], has_renderer=False, has_offscreen_renderer=False,
                 hard_reset=False, use_camera_obs=False, reward_shaping=True, control_freq=20)

for attempt in range(2):  # twice, to check the limit survives a reset
    env.reset()
    hinge_id = env.sim.model.joint_name2id(env.door.joints[0])
    print("hinge limit in degrees:", np.degrees(env.sim.model.jnt_range[hinge_id]).round())

for degrees in (0, 10, 17, 18, 23, 40, 60, 80):
    env.sim.data.qpos[env.hinge_qpos_addr] = np.radians(degrees)
    env.sim.forward()
    print(f"{degrees:>3} degrees -> reward {env.reward():.2f}")
```

</details>

**Check:** you should see this. The first three rewards may differ slightly, because they depend on how close the gripper is to the handle.

```
hinge limit in degrees: [ 0. 90.]
hinge limit in degrees: [ 0. 90.]
  0 degrees -> reward 0.00
 10 degrees -> reward 0.01
 17 degrees -> reward 0.01
 18 degrees -> reward 0.51
 23 degrees -> reward 0.57
 40 degrees -> reward 0.77
 60 degrees -> reward 1.00
 80 degrees -> reward 1.00
```

The jump between 17 and 18 degrees looks bigger here than it will in training, because in this test the arm isn't at the handle. When it is, the reward is already close to 0.5.

## Step 5: Measure the current model

You need a "before" number, or you can't tell whether training helped.

**Goal:** write `evaluate.py`, which runs a saved model for 20 attempts and reports the average score and the door's final angle.

**Hints**

- `load_actor(env, path)` from `watch.py` loads a model, and `list_snapshots()` from `snapshots.py` gives you `{episode: path}`.
- The play loop is the same as in `watch.py`, without `env.render()` or the sleep.
- Pass the same `seed=` to `suite.make` for every model, so they all face the same starting positions.
- Read the angle with `env.unwrapped.door_angle`. `GymWrapper` hides your class, and `unwrapped` gets it back.
- Don't add exploration noise. You're testing what the robot has learned.

<details>
<summary>Solution</summary>

```python
import argparse

import numpy as np
import torch as T
import robosuite as suite
from robosuite.wrappers import GymWrapper

import wide_door
from snapshots import list_snapshots
from watch import load_actor

parser = argparse.ArgumentParser()
parser.add_argument("episodes", type=int, nargs="+", help="which saved models to test")
parser.add_argument("--attempts", type=int, default=20)
args = parser.parse_args()

for episode in args.episodes:
    # The same seed for every model, so they all face the same starting positions.
    env = GymWrapper(suite.make(
        "WideDoor",
        robots=["Panda"],
        has_renderer=False,
        has_offscreen_renderer=False,
        hard_reset=False,
        use_camera_obs=False,
        horizon=300,
        reward_shaping=True,
        control_freq=20,
        seed=1234,
    ))
    actor = load_actor(env, list_snapshots()[episode])
    scores, final_angles = [], []

    for _ in range(args.attempts):
        observation, _ = env.reset()
        done, score = False, 0
        while not done:
            with T.no_grad():
                action = actor(T.tensor(observation, dtype=T.float).to(actor.device)).cpu().numpy()
            observation, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            score += reward
        scores.append(score)
        final_angles.append(np.degrees(env.unwrapped.door_angle))

    final_angles = np.array(final_angles)
    wide = np.degrees(wide_door.WIDE_ANGLE)
    print(f"Episode {episode}: average score {np.mean(scores):.0f} | "
          f"final angle: median {np.median(final_angles):.0f}, lowest {final_angles.min():.0f} degrees | "
          f"past 17 degrees: {(final_angles > 17).sum()}/{args.attempts} | "
          f"past {wide:.0f} degrees: {(final_angles > wide).sum()}/{args.attempts}")
```

</details>

**Check:** run `python evaluate.py 1100 1200`. These are the results from your own models:

| Model | Average score | Median final angle | Past 17 degrees | Past 55 degrees |
|---|---|---|---|---|
| Episode 1100 | 229 | 44 | 20/20 | 1/20 |
| Episode 1200 | 249 | 51 | 20/20 | 3/20 |

With the stop removed, the robot already opens the door to about 50 degrees without any extra training. What's left is to make it reach 60 reliably. These scores use the new reward, so don't compare them with the old scores of around 280.

## Step 6: Continue training

You're going to **fine-tune**: carry on from the trained model instead of starting again. The robot already knows how to reach, turn and pull, so it only has to learn to keep pulling.

**Goal:** make these changes in `main.py`.

| Change | From | To | Why |
|---|---|---|---|
| Import | | `import wide_door` | Registers your new door |
| `env_name` | `"Door"` | `"WideDoor"` | Uses it |
| `actor_learning_rate` | `0.001` | `0.0003` | Smaller steps, to adjust what it knows without wrecking it |
| `critic_learning_rate` | `0.001` | `0.0003` | Same reason |
| `Agent(...)` | | add `warmup=0` | Skips the random actions at the start |
| Save interval | `i % 100` | `i % 25` | More models to choose from |
| `n_games` | `10000` | `1500` | About 300 more episodes |

**Why `warmup=0` matters:** by default the agent acts randomly for its first 1,000 steps. That's useful for a new robot, but not for a trained one: the replay buffer starts empty, so most of what it first learns from would be random flailing. In a short trial from the episode 1100 model, the original settings scored 1 for three episodes and then swung between 6 and 267. With the settings above, it mostly stayed around 210.

Run `python main.py`. It continues the numbering from your latest saved model, and the learning rate is part of the TensorBoard label, so the new run appears as its own line. Expect 300 episodes to take roughly 1 to 1.5 hours.

**What to expect:** nothing is learned during the first four episodes, while the buffer fills. A dip after that is normal, because the critics have to adjust to the new reward. I only ran this recipe for 25 episodes, which shows that it starts stably, not that it reaches 60 degrees. Finding out is your experiment.

**Check:** test a few models as they're saved, and keep the best one, which isn't always the newest:

```
python evaluate.py 1200 1300 1400 1500
```

You're done when "past 55 degrees" is 18/20 or better.

## Step 7: Watch the result

**Goal:** make both viewers use the new door. Without this they still show the old door, with its stop at 23 degrees.

In `watch.py`:

- Add `import wide_door`.
- Change `"Door"` to `"WideDoor"`.
- Change `bool(base_env._check_success())` to `base_env.door_angle > wide_door.WIDE_ANGLE`, so that "opened" means wide open.

In `watch_grid.py`:

- Add `import wide_door` inside `record()`, next to the other imports there.
- Change `"Door"` to `"WideDoor"`.
- Change `bool(env.unwrapped._check_success())` to `env.unwrapped.door_angle > wide_door.WIDE_ANGLE`.
- In `video_path()`, change `f"ep{episode...` to `f"wide_ep{episode...`. Otherwise it reuses the clips you already recorded with the old door.

**Check:** the front view shows the angle best.

```
python watch_grid.py --stages 1200 1300 1400 1500 --camera frontview
```

## Debugging

| What you see | Likely cause |
|---|---|
| `Environment WideDoor not found` | `import wide_door` is missing from that file |
| The door still stops at 23 degrees | That file still uses `"Door"`, or the limit is set before `super()._setup_references()` |
| `no attribute 'door_angle'` | Use `env.unwrapped.door_angle` on a wrapped environment, and check that `@property` is there |
| Scores of about 1 for the first few episodes | `warmup=0` didn't reach `Agent(...)` |
| `Failed to load models. Starting from scratch` | Files are missing from `tmp\td3`, or you changed the layer sizes. Stop, and restore the backup |
| The score drops and stays low for 100 episodes or more | Restore the backup and try a smaller learning rate, such as `0.0001` |
| The score is fine but the angle isn't improving | Run `check_door.py` again. If the reward is right, train longer |
| The grid shows the old door | The `wide_ep` change is missing, so it's reusing old clips |

**Change one thing at a time.** Training is noisy, so if you change the reward and the learning rate together, you won't know which one made the difference.

**To go back to the model you had before:**

```
rmdir /S /Q tmp\td3
xcopy /E /I tmp\td3_ajar_backup tmp\td3
```

This deletes everything trained since the backup, so copy out any newer models you want to keep first.

## Ideas for later

- **Aim higher:** once 60 degrees is reliable, raise `TARGET_ANGLE` to 75 degrees and fine-tune again. Building up difficulty in stages is called **curriculum learning**.
- **Smoother movement:** subtract a small penalty for large actions, such as `0.01 * np.square(action).sum()`. Keep it small, or the robot will decide that staying still is best.
- **Harder starts:** vary the door's position more, and see whether the robot still copes.
