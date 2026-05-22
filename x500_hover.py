import time
import os
import sys
import numpy as np
import pybullet as p

_USE_CV2 = False
_USE_PLT = False
try:
    import cv2
    _USE_CV2 = True
except Exception:
    cv2 = None
    try:
        import matplotlib.pyplot as plt
        _USE_PLT = True
    except Exception:
        plt = None

# Force Python to look at the root repository directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from gym_pybullet_drones.envs.IMAVLandingAviary import IMAVLandingAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics


def main():
    init_xyzs = np.array([[1.5, 0.0, 1.0]])
    init_rpys = np.zeros((1, 3))

    env = IMAVLandingAviary(
        drone_model=DroneModel.X500,
        num_drones=1,
        physics=Physics.PYB,
        gui=True,
        record=True,
        output_folder="results/x500_imav_video",
        vision_attributes=True,
        initial_xyzs=init_xyzs,
        initial_rpys=init_rpys
    )

    if env.VISION_ATTR:
        env.IMG_RES = np.array([128, 96])
        if _USE_PLT:
            plt.ion()
            fig, ax = plt.subplots()
            img_artist = ax.imshow(np.zeros((env.IMG_RES[1], env.IMG_RES[0], 3), dtype=np.uint8))
            ax.set_title("X500 Onboard Camera")
            ax.axis("off")

    obs, _ = env.reset()
    hover_rpm = env.HOVER_RPM
    action = np.full((1, 4), hover_rpm, dtype=np.float32)

    print(f"Hover RPM: {hover_rpm:.2f}")

    for i in range(600):
        obs, reward, terminated, truncated, info = env.step(action)
        if env.VISION_ATTR:
            state = env._getDroneStateVector(0)
            pos = state[0:3]
            quat = state[3:7]
            rot_mat = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
            target = pos + np.dot(rot_mat, np.array([0.0, 0.0, -1.0]))
            cam_view = p.computeViewMatrix(cameraEyePosition=pos + np.array([0.0, 0.0, -env.L]),
                                            cameraTargetPosition=target,
                                            cameraUpVector=[1, 0, 0])
            cam_proj = p.computeProjectionMatrixFOV(fov=60.0,
                                                   aspect=env.IMG_RES[0]/env.IMG_RES[1],
                                                   nearVal=env.L,
                                                   farVal=1000.0)
            _, _, rgb, _, _ = p.getCameraImage(width=env.IMG_RES[0],
                                               height=env.IMG_RES[1],
                                               shadow=1,
                                               viewMatrix=cam_view,
                                               projectionMatrix=cam_proj,
                                               flags=p.ER_NO_SEGMENTATION_MASK)
            frame = np.reshape(rgb, (env.IMG_RES[1], env.IMG_RES[0], 4))[:, :, :3]
            if _USE_CV2:
                cv2.imshow("X500 Onboard Camera", frame)
                cv2.waitKey(1)
            elif _USE_PLT:
                img_artist.set_data(frame)
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
        if i % 60 == 0:
            print(f"Frame {i}: z={obs[0][2]:.3f}")
        time.sleep(1 / 240)

    if _USE_CV2:
        cv2.destroyAllWindows()
    env.close()


if __name__ == "__main__":
    main()
