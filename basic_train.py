import os
import stable_baselines3 as sb3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

def main():
    # 1. Setup a directory for our training telemetry logs
    log_dir = "./basic_hover_logs/"
    os.makedirs(log_dir, exist_ok=True)

    # 2. Initialize the standard Hover environment
    # We set gui=False here because training headlessly is roughly 10x faster.
    raw_env = HoverAviary(
        drone_model=DroneModel.CF2X,
        physics=Physics.PYB,
        gui=False 
    )

    # 3. Wrap the environment so Stable-Baselines3 can track stats
    env = Monitor(raw_env, log_dir)
    env = DummyVecEnv([lambda: env])

    # 4. Initialize the PPO (Proximal Policy Optimization) Agent
    # It uses an MLP (Multi-Layer Perceptron) policy network
    model = sb3.PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        n_steps=1024,
        batch_size=64,
        verbose=1,
        tensorboard_log=log_dir
    )

    # 5. Start the learning loop for 50,000 simulation frames
    print("Starting RL training loop... Watch the console for metrics!")
    model.learn(total_timesteps=50000, tb_log_name="ppo_hover")

    # 6. Save the trained neural network brain
    model.save(os.path.join(log_dir, "hover_brain"))
    print("Training complete! Model saved to ./basic_hover_logs/hover_brain.zip")

    env.close()

if __name__ == "__main__":
    main()
