import time
import numpy as np

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


def main():
    env = CtrlAviary(
        drone_model=DroneModel.X500,
        num_drones=1,
        physics=Physics.PYB,
        gui=True
    )

    obs, _ = env.reset()
    print("X500 environment initialized.")

    for i in range(240):
        action = np.zeros((1, 4))
        obs, reward, terminated, truncated, info = env.step(action)
        if i % 60 == 0:
            print(f"Frame {i}: z={obs[0][2]:.3f}")
        time.sleep(1/48)

    env.close()


if __name__ == "__main__":
    main()
