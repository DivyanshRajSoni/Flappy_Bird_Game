import gymnasium as gym
import flappy_bird_gymnasium
import torch
import yaml
import signal
import sys
from agent import DQNAgent

def train():
    # Load configuration
    with open("parameters.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Create environment
    env = gym.make("FlappyBird-v0")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Create agent
    agent = DQNAgent(state_dim, action_dim, config)
    
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Device: {agent.device}")
    print("\n=== INDEFINITE TRAINING MODE ===")
    print("Training will continue indefinitely. Press Ctrl+C to stop gracefully.\n")
    
    # Training loop
    best_score = -float('inf')
    episode = 0
    
    # Graceful shutdown handler
    def signal_handler(sig, frame):
        print(f"\n\nTraining interrupted! Saving final checkpoint...")
        agent.save(config['checkpoint_path'])
        agent.save("interrupted_model.pth")
        env.close()
        print(f"Final model saved. Trained for {episode} episodes.")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Infinite training loop
    while True:
        state, info = env.reset()
        total_reward = 0
        steps = 0
        
        for step in range(config['max_steps_per_episode']):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            agent.memory.add(state, action, reward, next_state, done)
            loss = agent.train()
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if done:
                break
        
        # Update target network
        if episode % config['target_update_frequency'] == 0:
            agent.update_target_network()
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Save checkpoint
        if episode % config['save_interval'] == 0 and episode > 0:
            agent.save(config['checkpoint_path'])
            print(f"Checkpoint saved at episode {episode}")
        
        # Track best score
        if total_reward > best_score:
            best_score = total_reward
            agent.save("best_model.pth")
        
        print(f"Episode {episode + 1} | Steps: {steps} | Reward: {total_reward:.2f} | Epsilon: {agent.epsilon:.3f} | Best: {best_score:.2f}")
        
        episode += 1

if __name__ == "__main__":
    train()
