import os
import gymnasium as gym
import stable_baselines3 as sb3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

# Import your custom environment directly from the package
from gym_pybullet_drones.envs.IMAVLandingAviary import IMAVLandingAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

def main():
    # 1. Create a directory to save checkpoints and TensorBoard logs
    log_dir = "./imav_logs/"
    os.makedirs(log_dir, exist_ok=True)

    # 2. Initialize your custom IMAV moving landing environment
    # We turn off the GUI during training to make physics computation blazing fast.
    raw_env = IMAVLandingAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        physics=Physics.PYB,
        gui=False,         # Headless training is up to 10x faster
        obstacles=False    # Focus purely on landing logic first
    )

    # 3. Wrap the environment for Stable-Baselines3 compatibility
    env = Monitor(raw_env, log_dir)
    env = DummyVecEnv([lambda: env])

    # 4. Set up the PPO (Proximal Policy Optimization) Agent
    # We use an MlpPolicy since our observation space is a flat state vector [dx, dy, dz, vx, vy, vz]
    model = sb3.PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,        # Discount factor for long-term rewards
        gae_lambda=0.95,
        verbose=1,
        tensorboard_log=log_dir
    )

    # 5. Kick off the training loop
    # 200,000 steps is a good baseline to see strong convergence on tracking
    print("Starting RL training for IMAV precision landing...")
    model.learn(total_timesteps=200000, tb_log_name="ppo_imav_landing")

    # 6. Save the trained neural network policy
    model_path = os.path.join(log_dir, "best_imav_landing_model")
    model.save(model_path)
    print(f"Training complete! Model saved to {model_path}")

    # Close the environment gracefully
    env.close()

if __name__ == "__main__":
    main()
