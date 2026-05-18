import time
import numpy as np
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

def main():
    # 1. Initialize the environment with the GUI turned ON so you can look at it
    env = HoverAviary(
        drone_model=DroneModel.CF2X, # Spawns a Crazyflie quadcopter model
        physics=Physics.PYB,        # Use standard PyBullet physics mechanics
        gui=True                    # Pop open the 3D window
    )

    # 2. Reset the world to get your initial observation state
    # obs contains details like: position, orientation, linear velocity, angular velocity
    obs, info = env.reset()
    print("Initial Drone State Vector:\n", obs)

    # 3. Run a manual loop for 500 simulation frames
    for i in range(500):
        
        # Create a dummy action. For standard setups, the action represents 
        # the target speeds or raw motor thrust commands. 
        # Let's just pass zeros to see what happens (the drone will drop due to gravity!)
        action = np.ones((1, 4))*0.0012

        # Step the physics forward by one frame
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Extract the drone's actual Z-height position from the observation array
        # In gym-pybullet-drones state vectors, index 2 is usually the altitude (Z)
        drone_height = obs[0][2]
        print(f"Frame {i}: Drone Altitude = {drone_height:.4f} meters")

        # Slow down the loop slightly so your human eyes can watch the GUI smoothly
        time.sleep(1/48)

    # 4. Clean up and close the window
    env.close()

if __name__ == "__main__":
    main()
