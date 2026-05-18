import time
import numpy as np
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics

def main():
    # 1. Initialize the environment
    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        physics=Physics.PYB,
        gui=True
    )

    env.reset()

    # 2. Initialize the PID Controller
    controller = DSLPIDControl(drone_model=DroneModel.CF2X)

    print("Flying a square pattern with PID tracking...")

    # Set targets
    target_pos = np.array([0.0, 0.0, 1.0])
    target_rpy = np.array([0.0, 0.0, 0.0])

    for i in range(400):
        # Tracing the square pattern waypoints
        if i < 100:
            target_pos = np.array([0.0, 0.0, 1.0])    # Hover at 1m
        elif i < 200:
            target_pos = np.array([0.6, 0.0, 1.0])    # Move forward
        elif i < 300:
            target_pos = np.array([0.6, 0.6, 1.0])    # Move right
        else:
            target_pos = np.array([0.0, 0.6, 1.0])    # Move back

        # 3. Get the current true state
        drone_state = env._getDroneStateVector(0)

        # 4. Compute motor RPMs from the PID controller
        computed_action, _, _ = controller.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP,
            state=drone_state,
            target_pos=target_pos,
            target_rpy=target_rpy
        )

        # 5. Push RPMs into the simulator (CtrlAviary expects values in [0, MAX_RPM])
        rpm_action = np.clip(computed_action, 0.0, env.MAX_RPM)
        action = np.array([rpm_action])
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Read absolute position coordinates from the state vector
        # (In v2+, obs contains the flat state vector directly)
        x, y, z = obs[0][0:3]
        print(f"Frame {i} -> Actual Position: X={x:.2f}, Y={y:.2f}, Z={z:.2f} | Target Z={target_pos[2]}")

        time.sleep(1/48)

    env.close()

if __name__ == "__main__":
    main()