import time
import os 
import gymnasium as gym
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import robosuite as suite
from robosuite.wrappers import GymWrapper
from td3_torch import Agent
from watch import reset_env

if __name__ == '__main__':
    if not os.path.exists('tmp/td3'):
        os.makedirs("tmp/td3")
    
    env_name = "Door"

    env = suite.make(
        env_name,
        robots=["Panda"],
        # controller_configs=suite.load_part_controller_config(default_controller="JOINT_VELOCITY"),
        has_renderer=True,
        use_camera_obs=False,
        horizon=300,
        render_camera="frontview",
        has_offscreen_renderer=False,
        hard_reset=False,
        reward_shaping=True,
        control_freq=20,
    )

    env = GymWrapper(env)

    actor_learning_rate = 0.001
    critic_learning_rate = 0.001
    batch_size = 128
    layer1_size = 256
    layer2_size = 128

    agent = Agent(actor_learning_rate=actor_learning_rate, critic_learning_rate=critic_learning_rate, tau=0.005,input_dims=env.observation_space.shape,
                  env=env, n_actions=env.action_space.shape[0], layer1_size=layer1_size, layer2_size=layer2_size, batch_size=batch_size,
                  noise=0)  # no exploration noise: show exactly what the robot learned

    n_games = 3
    bast_score = 0
    episode_identifier = f'0 - actor_learning_rate={actor_learning_rate} critic_learning_rate={critic_learning_rate} layer1_size={layer1_size} layer2_size={layer2_size}'

    agent.load_models()


    for i in range(n_games):
        observation = reset_env(env, env.unwrapped)  # keeps the same window open between episodes
        done = False
        score = 0

        while not done:
            action = agent.choose_action(observation, validation=True)
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            env.render()
            score+= reward
            observation = next_observation
            time.sleep(0.03)


        print(f'Episode: {i} Score: {score}')

    env.close()


    # obs, info = env.reset()
    # for _ in range(300):
    #     action = env.action_space.sample()
    #     obs, reward, terminated, truncated, info = env.step(action)
    #     env.render()
    #     if terminated or truncated:
    #         obs, info = env.reset()
    # env.close()