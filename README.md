# Atari-Breakout-DQN
Deep Q-Network (DQN) reinforcement learning agent built from scratch in PyTorch to play Atari Breakout (ALE/Breakout-v5) using Gymnasium.
# Atari Breakout — Deep Q-Network (DQN) from Scratch

A modular Deep Reinforcement Learning implementation built from scratch in **PyTorch** and **Gymnasium** to play *Atari Breakout* (`ALE/Breakout-v5`) directly from raw pixel frames.

## Overview
- **Environment & Preprocessing (`wrappers.py`):**
  - `ALE/Breakout-v5` with deterministic frame skipping (`frame_skip=4`) and random no-op starts (`noop_max=30`)
  - Grayscale conversion & resizing (`84 × 84`)
  - `FireResetWrapper` to automatically launch the ball on reset and after life loss
  - 4-frame stacking (`4 × 84 × 84` `uint8` tensors) to capture ball velocity and direction
- **Model Architecture (`model.py`):**
  - Classic DeepMind Nature DQN CNN (`Conv2d(4→32→64→64)` + `Linear(3136→512→4)`) with ~1.69M parameters and in-network `uint8` normalization
- **Experience Replay (`buffer.py`):**
  - GPU-resident circular replay buffer storing compact `uint8` frames to eliminate CPU-to-GPU transfer overhead during sampling
- **Agent & Training (`agent.py`, `train.py`):**
  - Online + frozen target Q-networks synced every 10,000 steps
  - Huber loss (`smooth_l1_loss`), reward clipping (`np.sign(reward)`), episodic life termination, gradient norm clipping, and linear ε-greedy decay (`1.0 → 0.01`)
  - Trained for **2,000,000 steps**, reaching a greedy (ε = 0.0) evaluation mean score of **137.6** (max **268** at ε = 0.01)

## Project Structure
Since the notebook uses `%%writefile` magic commands, running it automatically generates clean Python modules:
- `breakout_dqn.ipynb` — End-to-end walkthrough, sanity checks, training, and evaluation
- `wrappers.py` — Atari preprocessing and life-loss `FIRE` wrapper
- `model.py` — PyTorch convolutional Q-network
- `buffer.py` — GPU circular replay buffer
- `agent.py` — DQN action selection and Bellman update step
- `train.py` — Training loop, CSV logging, and checkpointing
- `eval_dqn.py` — Policy evaluation and MP4 gameplay recording

## Quick Start
1. **Install dependencies:**
   ```bash
   pip install gymnasium ale-py torch numpy opencv-python
   ```
2. **Run or train:**
   Open `breakout_dqn.ipynb` in Jupyter/Kaggle/Colab to run the pipeline, or train directly via Python:
   ```python
   from train import train
   agent = train(total_steps=2_000_000, save_dir="run1")
   ```
