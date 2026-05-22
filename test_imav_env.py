import time
from gym_pybullet_drones.envs.IMAVLandingAviary import IMAVLandingAviary

# Boot up the environment with the GUI turned on
env = IMAVLandingAviary(gui=True, record=False)
obs, info = env.reset()

print("[INFO] Environment initialized. Dropping X500...")

try:
    for i in range(1000):
        # Sample random motor throttles just to see it move
        action = env.action_space.sample() 
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Add a tiny sleep so your eyes can track it at 60fps
        time.sleep(1./240.) 
        
        if terminated or truncated:
            print(f"[INFO] Episode ended at step {i}. Resetting...")
            obs, info = env.reset()
            
except KeyboardInterrupt:
    print("[INFO] Test aborted by user.")
    
env.close()
