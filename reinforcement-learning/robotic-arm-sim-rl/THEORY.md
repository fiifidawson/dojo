# How the robot learns to open a door

A simulated Panda arm learns to open a door by trial and error. Nobody programs the movement. The arm tries actions, receives a score for each one, and gradually shifts towards actions that score higher. The algorithm is **TD3** (Twin Delayed Deep Deterministic Policy Gradient).

## The learning loop

Reinforcement learning repeats one cycle: the agent sees a **state**, picks an **action**, and the environment returns a **reward** and the next state.

| Term | In this project |
|---|---|
| State | 64 numbers describing the arm, gripper, door and handle |
| Action | 7 numbers between -1 and 1: how to move the hand (3), how to rotate it (3), and open or close the gripper (1) |
| Reward | A score from 0 to 1 at every step |
| Episode | One attempt: 300 steps at 20 steps per second, so 15 seconds |

The goal is to maximise the total reward over the episode, not just the next reward. Moving towards the handle is worth doing because of what it makes possible later.

## What the reward encourages

- **Reaching:** up to 0.25 per step, rising as the gripper gets close to the handle.
- **Turning the handle:** up to 0.25 more per step.
- **Door open:** a full 1.0 per step.

Giving partial credit is called **reward shaping**. Without it, the arm would score zero until it opened the door by pure luck, and would have almost nothing to learn from. The highest possible episode score is 300, and opening the door sooner scores more.

## Two kinds of network

**The actor** decides what to do. It takes the state and outputs an action.

**The critic** judges that decision. It takes a state and an action and estimates the **Q-value**: the total future reward to expect from there.

They improve together. The critic learns to predict rewards from experience, and the actor adjusts its actions in whatever direction the critic says is better.

## How the critic learns

The value of an action should equal the reward it gives now plus the value of what comes next. This is the **Bellman equation**:

$$Q(s, a) = r + \gamma \, Q(s', a')$$

The critic compares its prediction with the right-hand side and reduces the difference. The discount $\gamma = 0.99$ makes later rewards count slightly less, so the agent effectively looks about 100 steps (5 seconds) ahead.

The difficulty is that the critic learns from its own estimates. If those are too optimistic, the error feeds back on itself, and the actor learns to chase value that isn't there.

## The three ideas in TD3

TD3 adds three fixes for that problem to an earlier algorithm, DDPG.

1. **Twin critics.** Two critics estimate the value separately, and the lower estimate is used. This counters over-optimism.
2. **Delayed actor updates.** The actor updates once for every two critic updates, so it follows a judge that has had time to settle.
3. **Target smoothing.** A little noise is added to the next action when computing the target. The critic can't then reward one narrow, lucky action, because nearby actions must look good too.

## Supporting techniques

**Replay buffer.** Every step is stored, and training uses random batches of 128 past steps. Consecutive steps are nearly identical, so random sampling gives more varied lessons and lets each experience be reused.

**Target networks.** The actor and both critics each have a slow-moving copy that is used to compute the learning target. Each copy moves only 0.5% towards the real network per update ($\tau = 0.005$), which keeps the target from shifting too quickly.

**Exploration noise.** The actor always gives the same action for the same state, so random noise is added during training to make it try new things. The first 1,000 steps are entirely random.

## One training step

1. The actor picks an action and noise is added.
2. The simulator moves the arm and returns the reward and next state.
3. The step is stored in the replay buffer.
4. A random batch is drawn, and both critics are updated towards the Bellman target.
5. Every second update, the actor is improved and the target networks move slightly.

Learning starts once 1,280 steps are stored, which is during the fifth episode.

## Where to find it in the code

| File | Role |
|---|---|
| [main.py](main.py) | Sets up the door task and runs the training loop |
| [td3_torch.py](td3_torch.py) | The TD3 agent: choosing actions, learning, updating targets |
| [network.py](network.py) | The actor and critic networks |
| [buffer.py](buffer.py) | The replay buffer |
| [watch.py](watch.py) | Plays the latest saved actor |
| [snapshots.py](snapshots.py) | Keeps a numbered copy of the actor at each save |
| [watch_grid.py](watch_grid.py) | Plays several stages of training side by side |

## Reading the results

Scores are noisy, so judge the average over many episodes rather than any single one. Scores can also fall for a while, because the actor and critic are each learning from a moving target. An episode can score up to about 75 just by holding the gripper at the handle, so a rising score doesn't prove that the door is opening. Watch the robot to be sure.

## Further reading

- [Addressing Function Approximation Error in Actor-Critic Methods](https://arxiv.org/abs/1802.09477), the TD3 paper (Fujimoto et al., 2018)
- [Spinning Up: TD3](https://spinningup.openai.com/en/latest/algorithms/td3.html), a shorter practical explanation
