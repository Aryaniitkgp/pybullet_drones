import os
import numpy as np
import pybullet as p
from gymnasium import spaces
from gym_pybullet_drones.envs.BaseAviary import BaseAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

class IMAVLandingAviary(BaseAviary):
    """Custom environment featuring an active physical dynamic landing platform."""

    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 num_drones: int=1,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int=240,
                 ctrl_freq: int=48,
                 gui: bool=False,
                 record: bool=False,
                 obstacles: bool=False,
                 user_debug_gui: bool=True
                 ):
        
        super().__init__(drone_model=drone_model,
                         num_drones=num_drones,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obstacles=obstacles,
                         user_debug_gui=user_debug_gui
                         )

        # Landing pad motion settings (IMAV-style oscillations)
        # SDF reference: stroke_joint limits [-4, 4], spring_reference 4.0
        #               pitch_joint limits [-1.151, 0], spring_reference -0.2618
        self.pad_stroke_amp = 4.0
        self.pad_stroke_omega = 2.0 * np.pi * 0.5
        self.pad_stroke_limits = (-4.0, 4.0)
        self.pad_pitch_offset = -0.2618
        self.pad_pitch_amp = 0.2618
        self.pad_pitch_omega = 2.0 * np.pi * 0.5
        self.pad_pitch_limits = (-1.151, 0.0)

        # Load the landing pad and cache its joints
        self.pad_id = None
        self._loadLandingPad()

    def _loadLandingPad(self):
        """(Re)load the landing pad URDF and cache joint indices."""
        urdf_path = os.path.join(os.path.dirname(__file__), "dynamic_landing_pad.urdf")
        self.pad_id = p.loadURDF(
            urdf_path,
            basePosition=[0.0, 0.0, 0.0],
            useFixedBase=True,
            physicsClientId=self.CLIENT
        )

        self.stroke_joint_idx = None
        self.pitch_joint_idx = None
        self.pad_base_link_index = 1

        num_joints = p.getNumJoints(self.pad_id, physicsClientId=self.CLIENT)
        for j in range(num_joints):
            info = p.getJointInfo(self.pad_id, j, physicsClientId=self.CLIENT)
            joint_name = info[1].decode("utf-8")
            link_name = info[12].decode("utf-8")
            if joint_name == "stroke_joint":
                self.stroke_joint_idx = j
            if joint_name == "pitch_joint":
                self.pitch_joint_idx = j
            if link_name == "base_link":
                self.pad_base_link_index = j

        if self.stroke_joint_idx is None or self.pitch_joint_idx is None:
            raise ValueError("Landing pad joints not found in dynamic_landing_pad.urdf")

    def _actionSpace(self):
        """Action space: direct RPMs for each motor."""
        act_lower_bound = np.array([[0., 0., 0., 0.] for _ in range(self.NUM_DRONES)])
        act_upper_bound = np.array([[self.MAX_RPM, self.MAX_RPM, self.MAX_RPM, self.MAX_RPM]
                                    for _ in range(self.NUM_DRONES)])
        return spaces.Box(low=act_lower_bound, high=act_upper_bound, dtype=np.float32)

    def _observationSpace(self):
        """Observation space: relative pad position and drone velocity."""
        obs_lower_bound = np.array([[-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf]
                                    for _ in range(self.NUM_DRONES)])
        obs_upper_bound = np.array([[np.inf, np.inf, np.inf, np.inf, np.inf, np.inf]
                                    for _ in range(self.NUM_DRONES)])
        return spaces.Box(low=obs_lower_bound, high=obs_upper_bound, dtype=np.float32)

    def _ensureLandingPad(self):
        """Reload the landing pad if a reset cleared the simulation."""
        try:
            if self.pad_id is None:
                self._loadLandingPad()
                return
            p.getBodyInfo(self.pad_id, physicsClientId=self.CLIENT)
        except Exception:
            self._loadLandingPad()

    def _updateLandingPadMotion(self):
        """Drive the landing pad joints to follow the IMAV motion profile."""
        self._ensureLandingPad()
        t = self.step_counter * self.PYB_TIMESTEP
        target_y_stroke = self.pad_stroke_amp * np.sin(self.pad_stroke_omega * t)
        target_y_stroke = float(np.clip(target_y_stroke, *self.pad_stroke_limits))
        target_pitch = self.pad_pitch_offset + self.pad_pitch_amp * np.cos(self.pad_pitch_omega * t)
        target_pitch = float(np.clip(target_pitch, *self.pad_pitch_limits))

        p.setJointMotorControl2(bodyUniqueId=self.pad_id,
                                jointIndex=self.stroke_joint_idx,
                                controlMode=p.POSITION_CONTROL,
                                targetPosition=target_y_stroke,
                                force=1000.0,
                                physicsClientId=self.CLIENT)
        p.setJointMotorControl2(bodyUniqueId=self.pad_id,
                                jointIndex=self.pitch_joint_idx,
                                controlMode=p.POSITION_CONTROL,
                                targetPosition=target_pitch,
                                force=1000.0,
                                physicsClientId=self.CLIENT)

    def _computeObs(self):
        """Generates observations based on the TRUE physical location of the pad."""
        self._ensureLandingPad()
        # Query the link state of 'base_link' (Link index 1 in our URDF definition)
        # to capture exactly where the platform is moving in physical space.
        link_state = p.getLinkState(self.pad_id,
                                    self.pad_base_link_index,
                                    computeLinkVelocity=1,
                                    physicsClientId=self.CLIENT)
        pad_pos = np.array(link_state[0]) # [X, Y, Z]
        pad_vel = np.array(link_state[6]) # Linear velocity vector [Vx, Vy, Vz]

        # Sync internal properties for tracking mechanics
        self.pad_pos = pad_pos 
        self.pad_vel = pad_vel

        # Extract True Drone State
        drone_state = self._getDroneStateVector(0)
        drone_pos = drone_state[0:3]
        drone_vel = drone_state[10:13]

        # Relative tracking computation (ArUco emulation vector)
        relative_pos = self.pad_pos - drone_pos
        noise = np.random.normal(0, 0.015, size=3) # Sim-to-real camera jitter
        simulated_aruco_vector = relative_pos + noise

        obs = np.hstack([simulated_aruco_vector, drone_vel]).astype(np.float32)
        return np.array([obs])

    def _preprocessAction(self, action):
        """Clip and shape actions into motor RPMs."""
        action = np.array(action)
        if action.ndim == 1:
            action = action.reshape(1, -1)
        if action.shape[1] != 4:
            raise ValueError("IMAVLandingAviary expects action shape (NUM_DRONES, 4) with motor RPMs")
        return np.clip(action, 0.0, self.MAX_RPM)

    def step(self, action):
        """Overrides the environment physics step to move the physical joints."""
        self._updateLandingPadMotion()

        # Proceed with core base execution functions
        return super().step(action)

    def _computeReward(self):
        drone_state = self._getDroneStateVector(0)
        drone_pos = drone_state[0:3]
        dist = np.linalg.norm(self.pad_pos - drone_pos)
        
        reward = -1.0 * dist
        # If drone lands smoothly flat on the moving platform box
        if dist < 0.5 and 0.20 <= drone_pos[2] <= 0.32:
            reward += 10.0
        return reward

    def _computeTerminated(self):
        drone_state = self._getDroneStateVector(0)
        drone_pos = drone_state[0:3]
        if drone_pos[2] < 0.05 or drone_pos[2] > 4.0:
            return True
        return False

    def _computeTruncated(self):
        return True if self.step_counter > 600 else False

    def _computeInfo(self):
        return {}