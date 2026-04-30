import numpy as np
import gymnasium as gym
from gymnasium import spaces

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel
import pybullet as p

#CONSTANTS
SPEED = 0.5             #for velocity
MAX_STEPS = 4000
THRESHOLD_GOAL = 0.1   #for distance to target
GUI = True
TARGET_DISTANCE = 2
HORIZON = 0.3
CTRL_FREQ = 48

class DroneVelEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, gui=GUI):
        super().__init__()

        self.drone_model = DroneModel.CF2X
        self.env = CtrlAviary(drone_model=self.drone_model, num_drones=1, gui=gui)
        self.ctrl = DSLPIDControl(drone_model=self.drone_model)
        self.speed = SPEED
        self.threshold_goal = THRESHOLD_GOAL
        self.step_count = 0


        # DQN needs DISCRETE actions
        self.vel_table = np.array([
            [ 0.0,  0.0,  0.0],          # hover
            [ self.speed,  0.0,  0.0],   # +x
            [-self.speed,  0.0,  0.0],   # -x
            [ 0.0,  self.speed,  0.0],   # +y
            [ 0.0, -self.speed,  0.0],   # -y
            [ 0.0,  0.0,  self.speed],   # +z
            [ 0.0,  0.0, -self.speed],   # -z
        ], dtype=np.float32)
        self.action_space = spaces.Discrete(len(self.vel_table))

        # keep this simple first; adjust size to match your obs
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
        )

        self.target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    def _get_obs(self, obs):
        state = obs[0]
        drone_state = np.array(state[:12], dtype=np.float32)

        return np.concatenate([drone_state, self.target_pos])

    def reset(self, seed=None, options=None):
        self.step_count = 0
        super().reset(seed=seed)
        obs, info = self.env.reset()

        # sample target (keep z positive)
        self.target_pos = np.array([
            np.random.uniform(-TARGET_DISTANCE, TARGET_DISTANCE),
            np.random.uniform(-TARGET_DISTANCE, TARGET_DISTANCE),
            np.random.uniform(0.5, 1.5)
        ], dtype=np.float32)

        self.update_target_visual()

        return self._get_obs(obs), {}

    def step(self, action):
        self.step_count += 1
        vel_action = self.vel_table[action]

        obs = self.env._getDroneStateVector(0)  # current state of drone 0

        cur_pos = obs[0:3]
        cur_quat = obs[3:7]
        cur_vel = obs[10:13]
        cur_ang_vel = obs[13:16]
        print("cur_pos:")
        print(cur_pos)
        print("vel_action:")
        print(vel_action)
        print("HORIZON:")
        print(HORIZON)
        TARGET_POS = cur_pos + vel_action * HORIZON
        print("TARGET_POS:")
        print(TARGET_POS)
        rpm, _, _ = self.ctrl.computeControl(
            control_timestep=1/CTRL_FREQ,
            # control_timestep=self.env.CTRL_TIMESTEP,
            cur_pos=cur_pos,
            cur_quat=cur_quat,
            cur_vel=cur_vel,
            cur_ang_vel=cur_ang_vel,
            target_pos=TARGET_POS,          # keep altitude/position roughly stable
            # target_rpy=np.zeros(3),
            # target_vel=vel_action,
        )

        action_rpm = np.zeros((1, 4), dtype=np.float32)
        action_rpm[0, :] = rpm

        next_obs, reward, terminated, truncated, info = self.env.step(action_rpm)
        next_obs = self._get_obs(next_obs)

        # ADD REWARD HERE
        dist = np.linalg.norm(cur_pos - self.target_pos)
        reward = -dist

        if dist < self.threshold_goal:
            terminated = True
        
        if self.step_count >= MAX_STEPS:
            truncated = True

        # info = {
        #     "distance": float(dist),
        #     "is_success": float(terminated),
        # }

        return next_obs, reward, terminated, truncated, info

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()



    def update_target_visual(self):
        # Remove old target if it exists
        # if self.target_id is not None:
        #     p.removeBody(self.target_id)

        # Create new visual
        target_visual = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=0.08,
            rgbaColor=[1, 0, 0, 1]
        )

        # self.target_id = p.createMultiBody(
        self.target_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=target_visual,
            basePosition=self.target_pos
        )