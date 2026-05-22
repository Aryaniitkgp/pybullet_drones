import sys
import os
import time
import numpy as np
import pybullet as p

# Force Python to look at the root repository directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from gym_pybullet_drones.envs.IMAVLandingAviary import IMAVLandingAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


def main():
    # Initialize your custom environment with the GUI turned ON
    env = IMAVLandingAviary(
        drone_model=DroneModel.CF2X,
        physics=Physics.PYB,
        gui=True
    )

    obs, _ = env.reset()
    print("Your IMAV Landing Env opened successfully!")
    print("Initial Vector (dx, dy, dz, vx, vy, vz):", obs)

    paused = False
    for i in range(200):
        keys = p.getKeyboardEvents()
        if ord('q') in keys and keys[ord('q')] & p.KEY_WAS_TRIGGERED:
            paused = not paused

        if paused:
            time.sleep(1/48)
            continue

    # Pass a standard zero action (letting it rest/fall)
    # just to watch the environment step through its logic
        action = np.zeros((1, 4))
        obs, reward, terminated, truncated, info = env.step(action)

        if i % 20 == 0:
            print(f"Frame {i} -> Relative Distance Vector to Pad: X={obs[0][0]:.2f}, Y={obs[0][1]:.2f}, Z={obs[0][2]:.2f}")

        time.sleep(1/48)

    env.close()
    print("Test complete!")


if __name__ == "__main__":
    main()
