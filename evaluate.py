import gymnasium as gym
import flappy_bird_gymnasium
import torch
import yaml
import os
from agent import DQNAgent

def evaluate(num_episodes=10, render=True, model_path=None):
    """Evaluate the trained agent's performance"""
    
    with open("parameters.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Determine which model to load
    if model_path is None:
        # Try to load the best model first
        if os.path.exists("best_model.pth"):
            model_path = "best_model.pth"
            print("Loading best_model.pth")
        elif os.path.exists(config['checkpoint_path']):
            model_path = config['checkpoint_path']
            print(f"Loading {config['checkpoint_path']}")
        elif os.path.exists("interrupted_model.pth"):
            model_path = "interrupted_model.pth"
            print("Loading interrupted_model.pth")
        else:
            print("❌ No trained model found!")
            print("Train the agent first with: python train.py")
            return
    
    # Create environment
    render_mode = "human" if render else None
    env = gym.make("FlappyBird-v0", render_mode=render_mode)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Create and load agent
    agent = DQNAgent(state_dim, action_dim, config)
    agent.load(model_path)
    agent.epsilon = 0.0  # No exploration, pure exploitation
    
    print(f"\n{'='*60}")
    print(f"🤖 AGENT EVALUATION - Model: {model_path}")
    print(f"{'='*60}")
    print(f"Device: {agent.device}")
    print(f"Running {num_episodes} episodes...\n")
    
    # Statistics
    scores = []
    steps_list = []
    
    try:
        for episode in range(num_episodes):
            state, info = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                # Agent selects action (0: do nothing, 1: flap)
                action = agent.select_action(state)
                
                # Take action in environment
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                total_reward += reward
                steps += 1
                state = next_state
            
            scores.append(total_reward)
            steps_list.append(steps)
            
            # Display episode results
            action_label = "FLAP" if action == 1 else "IDLE"
            print(f"Episode {episode + 1}/{num_episodes} | "
                  f"Score: {total_reward:.2f} | "
                  f"Steps: {steps} | "
                  f"Last Action: {action_label}")
        
        # Summary statistics
        print(f"\n{'='*60}")
        print(f"📊 PERFORMANCE SUMMARY")
        print(f"{'='*60}")
        print(f"Average Score:  {sum(scores)/len(scores):.2f}")
        print(f"Best Score:     {max(scores):.2f}")
        print(f"Worst Score:    {min(scores):.2f}")
        print(f"Average Steps:  {sum(steps_list)/len(steps_list):.1f}")
        print(f"Max Steps:      {max(steps_list)}")
        print(f"{'='*60}\n")
        
    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted!")
    finally:
        env.close()

def compare_models():
    """Compare untrained vs trained agent"""
    print("\n" + "="*60)
    print("🆚 COMPARISON: Random Agent vs Trained Agent")
    print("="*60)
    
    with open("parameters.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    env = gym.make("FlappyBird-v0")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Test random agent
    print("\n1️⃣ RANDOM AGENT (Untrained):")
    random_agent = DQNAgent(state_dim, action_dim, config)
    random_agent.epsilon = 1.0  # Always random
    
    random_scores = []
    for i in range(10):
        state, _ = env.reset()
        total_reward = 0
        done = False
        while not done:
            action = random_agent.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        random_scores.append(total_reward)
    
    print(f"   Average Score: {sum(random_scores)/len(random_scores):.2f}")
    
    # Test trained agent
    print("\n2️⃣ TRAINED AGENT:")
    if os.path.exists("best_model.pth"):
        trained_agent = DQNAgent(state_dim, action_dim, config)
        trained_agent.load("best_model.pth")
        trained_agent.epsilon = 0.0
        
        trained_scores = []
        for i in range(10):
            state, _ = env.reset()
            total_reward = 0
            done = False
            while not done:
                action = trained_agent.select_action(state)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
            trained_scores.append(total_reward)
        
        trained_avg = sum(trained_scores)/len(trained_scores)
        random_avg = sum(random_scores)/len(random_scores)
        
        print(f"   Average Score: {trained_avg:.2f}")
        print(f"\n{'='*60}")
        
        if trained_avg > random_avg:
            improvement = trained_avg - random_avg
            print(f"✅ TRAINED AGENT IS BETTER!")
            print(f"   Score improved by: +{improvement:.2f} points")
            print(f"   Random: {random_avg:.2f} → Trained: {trained_avg:.2f}")
        else:
            print(f"❌ Agent needs more training")
            print(f"   Random: {random_avg:.2f} vs Trained: {trained_avg:.2f}")
        
        print(f"{'='*60}\n")
    else:
        print("   ❌ No trained model found!")
    
    env.close()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--compare":
            compare_models()
        elif sys.argv[1] == "--no-render":
            evaluate(num_episodes=10, render=False)
        else:
            print("Usage:")
            print("  python evaluate.py              # Watch agent play (with graphics)")
            print("  python evaluate.py --no-render  # Fast evaluation (no graphics)")
            print("  python evaluate.py --compare    # Compare random vs trained")
    else:
        evaluate(num_episodes=5, render=True)
