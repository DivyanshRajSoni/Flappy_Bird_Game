"""
Quick test to verify the Flappy Bird game setup works
"""
import sys

def test_imports():
    print("Testing imports...")
    try:
        import gymnasium as gym
        print("✓ gymnasium")
    except ImportError:
        print("✗ gymnasium - Run: pip install gymnasium")
        return False
    
    try:
        import flappy_bird_gymnasium
        print("✓ flappy_bird_gymnasium")
    except ImportError:
        print("✗ flappy_bird_gymnasium - Run: pip install flappy-bird-gymnasium")
        return False
    
    try:
        import torch
        print(f"✓ torch (version {torch.__version__})")
    except ImportError:
        print("✗ torch - Run: pip install torch")
        return False
    
    try:
        import yaml
        print("✓ yaml")
    except ImportError:
        print("✗ yaml - Run: pip install pyyaml")
        return False
    
    try:
        import numpy
        print(f"✓ numpy (version {numpy.__version__})")
    except ImportError:
        print("✗ numpy - Run: pip install numpy")
        return False
    
    return True

def test_modules():
    print("\nTesting local modules...")
    try:
        from dqn import DQN
        print("✓ dqn.py")
    except Exception as e:
        print(f"✗ dqn.py - {e}")
        return False
    
    try:
        from experience_replay import ReplayBuffer
        print("✓ experience_replay.py")
    except Exception as e:
        print(f"✗ experience_replay.py - {e}")
        return False
    
    try:
        from agent import DQNAgent
        print("✓ agent.py")
    except Exception as e:
        print(f"✗ agent.py - {e}")
        return False
    
    return True

def test_environment():
    print("\nTesting Flappy Bird environment...")
    try:
        import gymnasium as gym
        import flappy_bird_gymnasium
        
        env = gym.make("FlappyBird-v0")
        state, info = env.reset()
        print(f"✓ Environment created successfully")
        print(f"  - State shape: {state.shape}")
        print(f"  - Action space: {env.action_space}")
        env.close()
        return True
    except Exception as e:
        print(f"✗ Environment test failed - {e}")
        return False

def main():
    print("=" * 50)
    print("Flappy Bird Game - Setup Test")
    print("=" * 50)
    
    if not test_imports():
        print("\n❌ Import test failed. Please install missing dependencies:")
        print("   pip install -r requirements.txt")
        return
    
    if not test_modules():
        print("\n❌ Module test failed. Check the error messages above.")
        return
    
    if not test_environment():
        print("\n❌ Environment test failed.")
        return
    
    print("\n" + "=" * 50)
    print("✅ All tests passed! Your Flappy Bird game is ready.")
    print("=" * 50)
    print("\nNext steps:")
    print("  1. Train the agent: python train.py")
    print("  2. Play the game: python game_flappy_bird.py")

if __name__ == "__main__":
    main()
