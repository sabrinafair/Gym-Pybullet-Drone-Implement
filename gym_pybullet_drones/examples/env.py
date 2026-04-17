import numpy as np
import gymnasium as gym
from gymnasium import spaces

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel
import pybullet as p
SPEED = 0.5
MAX_STEPS = 50000
THRESHOLD_GOAL = 0.75
GUI = True

class DroneVelEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super().__init__()

        self.drone_model = DroneModel.CF2X
        self.env = CtrlAviary(drone_model=self.drone_model, num_drones=1, gui=GUI)
        self.ctrl = DSLPIDControl(drone_model=self.drone_model)
        self.speed = SPEED
        self.threshold_goal = THRESHOLD_GOAL
        self.step_count = 0


        # DQN needs DISCRETE actions
        self.vel_table = np.array([
            [ 0.0,  0.0,  0.0],   # hover
            [ self.speed,  0.0,  0.0],   # +x
            [-self.speed,  0.0,  0.0],   # -x
            [ 0.0,  self.speed,  0.0],   # +y
            [ 0.0, -self.speed,  0.0],   # -y
            [ 0.0,  0.0,  self.speed],   # +z
            [ 0.0,  0.0, -self.speed],   # -z
        ], dtype=np.float32)
        self.action_space = spaces.Discrete(len(self.vel_table))
        print("action space")
        print(self.action_space)

        # keep this simple first; adjust size to match your obs
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
        )

        print("observation_space")
        print(self.observation_space)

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
            np.random.uniform(-1, 1),
            np.random.uniform(-1, 1),
            np.random.uniform(0.5, 1.5)
        ], dtype=np.float32)

        self.update_target_visual()

        return self._get_obs(obs), {}

    def step(self, action):
        vel_action = self.vel_table[action]

        obs = self.env._getDroneStateVector(0)  # current state of drone 0

        cur_pos = obs[0:3]
        cur_quat = obs[3:7]
        cur_vel = obs[10:13]
        cur_ang_vel = obs[13:16]

        rpm, _, _ = self.ctrl.computeControl(
            control_timestep=self.env.CTRL_TIMESTEP,
            cur_pos=cur_pos,
            cur_quat=cur_quat,
            cur_vel=cur_vel,
            cur_ang_vel=cur_ang_vel,
            target_pos=self.target_pos,          # keep altitude/position roughly stable
            target_rpy=np.zeros(3),
            target_vel=vel_action,
        )

        action_rpm = np.zeros((1, 4), dtype=np.float32)
        action_rpm[0, :] = rpm

        next_obs, reward, terminated, truncated, info = self.env.step(action_rpm)
        next_obs = self._get_obs(next_obs)

        # ✅ ADD REWARD HERE
        dist = np.linalg.norm(cur_pos - self.target_pos)
        reward = -dist - 0.05*np.linalg.norm(cur_vel)

        if dist < self.threshold_goal:
            terminated = True
        
        if self.step_count >= MAX_STEPS:
            terminated = True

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