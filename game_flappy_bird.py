import gymnasium as gym
import flappy_bird_gymnasium
import torch
import yaml
import os
from agent import DQNAgent

def play():
    with open("parameters.yaml", "r") as f:
        config = yaml.safe_load(f)

    env = gym.make("FlappyBird-v0", render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(state_dim, action_dim, config)
    
    if os.path.exists(config['checkpoint_path']):
        agent.load(config['checkpoint_path'])
        print(f"Loaded checkpoint from {config['checkpoint_path']}")
        agent.epsilon = 0.0 # No exploration during play
    else:
        print("No checkpoint found. Playing with random agent.")

    try:
        while True:
            state, info = env.reset()
            done = False

            while not done:
                action = agent.select_action(state)
                state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                env.render()
    finally:
        env.close()

if __name__ == "__main__":
    play()
