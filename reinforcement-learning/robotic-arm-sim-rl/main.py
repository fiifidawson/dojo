import time
import os 
import gymnasium as gym
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import robosuite as suite
from robosuite.wrappers import GymWrapper
from network import *
from buffer import ReplayBuffer
from network import CriticNetwork, ActorNetwork
import warnings
warnings.filterwarnings("ignore")
from td3_torch import Agent
from snapshots import latest_episode, save_snapshot


if __name__ == '__main__':
    if not os.path.exists('tmp/td3'):
        os.makedirs("tmp/td3")
    
    env_name = "Door"

    env = suite.make(
        env_name,
        robots=["Panda"],
        # controller_configs=suite.load_part_controller_config(default_controller="JOINT_VELOCITY"),
        has_renderer=False,
        has_offscreen_renderer=False,  # on by default, and leaks memory on every reset
        hard_reset=False,  # reuse the simulation instead of rebuilding it each episode
        use_camera_obs=False,
        horizon=300,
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
                  env=env, n_actions=env.action_space.shape[0], layer1_size=layer1_size, layer2_size=layer2_size, batch_size=batch_size)

    writer = SummaryWriter('logs')
    n_games = 10000

    ## Experiment
    
    for experiment in range(10):
        best_score = 0
        episode_identifier = f'{experiment} - actor_learning_rate={actor_learning_rate} critic_learning_rate={critic_learning_rate} layer1_size={layer1_size} layer2_size={layer2_size}'

        # agent.load_models()

        first_episode = latest_episode()  # carry on the numbering after a restart

        for i in range(first_episode, n_games):
            observation, info = env.reset()
            done = False
            score = 0

            while not done:
                action = agent.choose_action(observation)
                next_observation, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                score+= reward
                agent.remember(observation, action, reward, next_observation, done)
                agent.learn()
                observation = next_observation

            writer.add_scalar(f"Score - {episode_identifier}", score, global_step=i)

            if i % 100 == 0:
                agent.save_models()
                save_snapshot(agent.actor.checkpoint_file, i)

            print(f'Episode: {i} Score: {score}')

            actor_learning_rate = actor_learning_rate * 0.8

    ## Main
    
    # best_score = 0
    # episode_identifier = f'{experiment} - actor_learning_rate={actor_learning_rate} critic_learning_rate={critic_learning_rate} layer1_size={layer1_size} layer2_size={layer2_size}'

    # # agent.load_models()

    # first_episode = latest_episode()  # carry on the numbering after a restart

    # for i in range(first_episode, n_games):
    #     observation, info = env.reset()
    #     done = False
    #     score = 0

    #     while not done:
    #         action = agent.choose_action(observation)
    #         next_observation, reward, terminated, truncated, info = env.step(action)
    #         done = terminated or truncated
    #         score+= reward
    #         agent.remember(observation, action, reward, next_observation, done)
    #         agent.learn()
    #         observation = next_observation

    #     writer.add_scalar(f"Score - {episode_identifier}", score, global_step=i)

    #     if i % 100 == 0:
    #         agent.save_models()
    #         save_snapshot(agent.actor.checkpoint_file, i)

    #     print(f'Episode: {i} Score: {score}')