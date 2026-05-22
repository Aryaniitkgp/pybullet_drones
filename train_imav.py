import os
import numpy as np
from stable_baselines3 import PPO
from gym_pybullet_drones.envs.IMAVLandingAviary import IMAVLandingAviary

# 1. Setup the Drop Zone
# We spawn the drone directly at [X=0, Y=0, Z=3.0 meters]
start_pos = np.array([[0.0, 0.0, 3.0]])

print("[INFO] Building Headless Training Environment...")
# GUI is False so it can train at 10,000+ frames per second
env = IMAVLandingAviary(initial_xyzs=start_pos, gui=False)

# 2. Build the PPO Neural Network Brain
# MlpPolicy is a standard feed-forward neural network
# We enable tensorboard to track the AI's learning curve
model = PPO("MlpPolicy", 
            env, 
            verbose=1, 
            learning_rate=0.0003,
            tensorboard_log="./imav_tensorboard/")

# 3. Train the Agent
print("[INFO] Beginning PPO Training Loop...")
print("[INFO] Go grab a coffee, this will take a while to crush the math...")

# 1,000,000 steps is a solid baseline for a moving target task
model.learn(total_timesteps=1000000) 

# 4. Save the Brain
os.makedirs("models", exist_ok=True)
model.save("models/x500_imav_lander")
print("[INFO] Training complete! Neural network saved to models/x500_imav_lander.zip")

env.close()
