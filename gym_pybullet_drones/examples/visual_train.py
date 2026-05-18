import os
import time
import stable_baselines3 as sb3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

def main():
    log_dir = "./visual_hover_logs/"
    os.makedirs(log_dir, exist_ok=True)

    # TURN GUI ON FOR VISUAL TRAINING
    env = HoverAviary(
        drone_model=DroneModel.CF2X,
        physics=Physics.PYB,
        gui=True 
    )

    env = Monitor(env, log_dir)
    env = DummyVecEnv([lambda: env])

    # Standard PPO setup
    model = sb3.PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        n_steps=1024,
        batch_size=64,
        verbose=1,
        tensorboard_log=log_dir
    )

    print("Starting visual training loop! Watch the 3D GUI window...")
    # Shorter timestep limit just to observe the behavior change
    model.learn(total_timesteps=15000, tb_log_name="ppo_visual")

    env.close()

if __name__ == "__main__":
    main()
