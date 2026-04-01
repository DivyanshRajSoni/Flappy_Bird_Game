# Flappy Bird with Deep Q-Learning

A Flappy Bird clone trained with a Deep Q-Network (DQN) agent using PyTorch.

The agent learns to play Flappy Bird from raw game state using reinforcement learning, experience replay, and an epsilon-greedy exploration strategy.

## Features

- DQN-based agent implemented in PyTorch
- Experience replay buffer for stable training
- Configurable hyperparameters via `parameters.yaml`
- Training script with checkpointing
- Visual game to watch the trained agent play

## Requirements

- Python 3.9+ (recommended)
- PyTorch (see `requirements.txt`)

Install all required packages with:

```bash
pip install -r requirements.txt
```

## Installation

1. (Optional) Create and activate a virtual environment:

	```bash
	python -m venv .venv
	.venv\Scripts\activate  # Windows
	# source .venv/bin/activate  # Linux / macOS
	```

2. Install dependencies:

	```bash
	pip install -r requirements.txt
	```

## Usage

### Train the agent

```bash
python train.py
```

This will start training a DQN agent to play Flappy Bird. Checkpoints and the best model are saved as `.pth` files (for example `best_model.pth`).

### Watch the trained agent play

```bash
python game_flappy_bird.py
```

This loads the trained model (if available) and runs the Flappy Bird game with the agent acting in real time. If no checkpoint is found, the game will run with an untrained / random agent.

### Evaluate a trained model (optional)

If `evaluate.py` is provided, you can run evaluation-only episodes without rendering (or with limited rendering) to measure performance:

```bash
python evaluate.py
```

## Configuration

Most training-related hyperparameters are defined in `parameters.yaml`, including (but not limited to):

- `gamma`: Discount factor
- `epsilon`: Initial exploration rate
- `epsilon_decay`: How fast epsilon decreases over time
- `epsilon_min`: Minimum exploration rate
- `learning_rate`: Neural network learning rate
- `batch_size`: Mini-batch size for updates
- `episodes`: Number of training episodes

Adjust these values to experiment with different training behaviors.

## Project Structure

- `agent.py` – DQN agent logic and training interface
- `dqn.py` – Neural network architecture for Q-value approximation
- `experience_replay.py` – Replay buffer implementation
- `train.py` – Main training loop script
- `game_flappy_bird.py` – Flappy Bird game and agent interaction (visualization)
- `evaluate.py` – Evaluation script for trained models (if present)
- `parameters.yaml` – Configuration for training and environment
- `requirements.txt` – Python dependencies

## Acknowledgements

This project is inspired by the classic Flappy Bird game and standard Deep Q-Learning approaches from reinforcement learning literature.
