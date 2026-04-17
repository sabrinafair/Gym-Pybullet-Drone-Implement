from gymnasium import spaces
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Discrete
from stable_baselines3 import DQN

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import DroneModel, ObservationType, ActionType

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import pybullet as p
############################################################
# DISCRETE VELOCITY ENV
############################################################
#### SETTINGS ###############################################
NUM_DRONES = 1

INIT_XYZS = np.array([[i, 0, 0.2] for i in range(NUM_DRONES)])

# TARGET_POS = np.array([0.5, 0.5, 1.0])
HORIZON = 0.3
# TARGET_POS = cur_pos + get_velocity() * horizon
CTRL_FREQ = 48

MAX_STEPS = 500

#############################################################
class RewardPrinter(BaseCallback):

    def __init__(self, verbose=1):
        super().__init__(verbose)

    def _on_step(self) -> bool:

        if "episode" in self.locals["infos"][0]:

            ep_reward = self.locals["infos"][0]["episode"]["r"]
            ep_length = self.locals["infos"][0]["episode"]["l"]

            print(
                f"Step {self.num_timesteps} | "
                f"Episode reward: {ep_reward:.3f} | "
                f"length: {ep_length}"
            )

        return True

class DQNVelocityEnv(CtrlAviary):

    def __init__(self, gui=False):
        # bounds for random goal
        self.target_id = None
        self.goal_min = np.array([-2, -2, 0.5])
        self.goal_max = np.array([2, 2, 2])
        self.goal = None

        # distance threshold for success
        self.goal_threshold = 0.75

                # random goal each episode
        self.goal = np.random.uniform(
            self.goal_min,
            self.goal_max
        )

        self.step_count = 0
        self.max_steps = MAX_STEPS

        super().__init__(
            drone_model=DroneModel.CF2X,
            num_drones=NUM_DRONES,
            initial_xyzs=INIT_XYZS,
            gui=True,
            ctrl_freq=CTRL_FREQ
        )

        # 7 discrete velocity actions
        self.action_space = Discrete(7)

        self.speed = 0.5

        self.controllers = [
        DSLPIDControl(drone_model=DroneModel.CF2X)
        for _ in range(NUM_DRONES)
        ]

        obs_lower_bound = np.array([
            [-np.inf, -np.inf, 0.,     # XYZ
            -1., -1., -1., -1.,       # quaternion
            -np.pi, -np.pi, -np.pi,  # rpy
            -np.inf, -np.inf, -np.inf,  # velocity
            -np.inf, -np.inf, -np.inf,  # angular vel
            0., 0., 0., 0.,          # motor RPMs
            -np.inf, -np.inf, -np.inf  # 🔥 goal XYZ
            ]
            for _ in range(self.NUM_DRONES)
        ])

        obs_upper_bound = np.array([
            [np.inf, np.inf, np.inf,
            1., 1., 1., 1.,
            np.pi, np.pi, np.pi,
            np.inf, np.inf, np.inf,
            np.inf, np.inf, np.inf,
            self.MAX_RPM, self.MAX_RPM, self.MAX_RPM, self.MAX_RPM,
            np.inf, np.inf, np.inf  # 🔥 goal XYZ
            ]
            for _ in range(self.NUM_DRONES)
        ])

        self.observation_space = spaces.Box(low=obs_lower_bound, high=obs_upper_bound, dtype=np.float32)

        obs, info = self.reset()

        # self.state = obs[0]
        self.state = obs[:, :20][0] #0 is to get the first drone, update when implementing multidrone


    # def _observationSpace(self):

    #     obs_lower_bound = np.array([
    #         [-np.inf, -np.inf, 0.,     # XYZ
    #         -1., -1., -1., -1.,       # quaternion
    #         -np.pi, -np.pi, -np.pi,  # rpy
    #         -np.inf, -np.inf, -np.inf,  # velocity
    #         -np.inf, -np.inf, -np.inf,  # angular vel
    #         0., 0., 0., 0.,          # motor RPMs
    #         -np.inf, -np.inf, -np.inf  # 🔥 goal XYZ
    #         ]
    #         for _ in range(self.NUM_DRONES)
    #     ])

    #     obs_upper_bound = np.array([
    #         [np.inf, np.inf, np.inf,
    #         1., 1., 1., 1.,
    #         np.pi, np.pi, np.pi,
    #         np.inf, np.inf, np.inf,
    #         np.inf, np.inf, np.inf,
    #         self.MAX_RPM, self.MAX_RPM, self.MAX_RPM, self.MAX_RPM,
    #         np.inf, np.inf, np.inf  # 🔥 goal XYZ
    #         ]
    #         for _ in range(self.NUM_DRONES)
    #     ])

    #     return spaces.Box(low=obs_lower_bound, high=obs_upper_bound, dtype=np.float32)
    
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
            basePosition=self.goal
        )

    def step(self, action):
        self.step_count += 1
        # controllers = [
        # DSLPIDControl(drone_model=DroneModel.CF2X)
        # for _ in range(NUM_DRONES)
        # ]
        vx, vy, vz, yaw = 0, 0, 0, 0
        action_rpm = np.zeros((1, 4))
        


        if action == 0:
            vz = self.speed     # up

        elif action == 1:
            vz = -self.speed    # down

        elif action == 2:
            vx = self.speed     # forward

        elif action == 3:
            vx = -self.speed    # backward

        elif action == 4:
            vy = self.speed     # left

        elif action == 5:
            vy = -self.speed    # right

        elif action == 6:
            pass                # hover

        vel_action = np.array([vx, vy, vz])

        state = self.state

        cur_pos = state[0:3]
        cur_quat = state[3:7]
        cur_vel = state[10:13]
        cur_ang_vel = state[13:16]
        # print("cur_pos:")
        # print(cur_pos)
        # print("vel_action:")
        # print(vel_action)
        # print("HORIZON:")
        # print(HORIZON)
        TARGET_POS = cur_pos + vel_action * HORIZON
        

        rpm, pos_e, yaw_e = self.controllers[0].computeControl(
            control_timestep=1/CTRL_FREQ,
            cur_pos=cur_pos,
            cur_quat=cur_quat,
            cur_vel=cur_vel,
            cur_ang_vel=cur_ang_vel,
            target_pos=TARGET_POS
        )

        action_rpm[0, :] = rpm
        # vel_action = np.array([vx, vy, vz, yaw])

        obs, reward, terminated, truncated, info = super().step(action_rpm)
        # self.state = obs[0]
        self.state = obs[:, :20][0]

        return obs, reward, terminated, truncated, info
    
    # def reset(self, seed=None, options=None):

    #     # random starting position around hover point
    #     # self.INIT_XYZS = np.array([[ 
    #     #     np.random.uniform(-0.2,0.2),
    #     #     np.random.uniform(-0.2,0.2),
    #     #     np.random.uniform(0.8,1.2)
    #     # ]])

    #     return super().reset(seed=seed)

    # def _isDone(self):
    #     # Custom logic here
    #     if <condition_met>:
    #         return True
    #     return False
    def _computeObs(self):

        obs = super()._computeObs()

        # added goal to obs so:
        # drone_states = obs[:, :20]   # (N, 20)
        # goals = obs[:, 20:]          # (N, 3)
        
        # append goal to each drone's observation
        goal_obs = np.tile(self.goal, (self.NUM_DRONES, 1))
        # print("goal_obs")
        # print(goal_obs)
        # print("np.hstack([obs, goal_obs])")
        # print(np.hstack([obs, goal_obs]))
        # print("obs")
        # print(obs)
        return np.hstack([obs, goal_obs])
        # return obs

    def _computeTerminated(self):

        state = self._getDroneStateVector(0)
        pos = state[0:3]

        distance = np.linalg.norm(pos - self.goal)

        if distance < self.goal_threshold:
            # print("Goal reached!")
            return True
        
        if self.step_count >= MAX_STEPS:
            return True

        return False
    
    def _computeReward(self):
        """
        Overrides the reward function to implement custom logic.
        """
        # # Example: Calculate current state errors
        # state = self._getDroneStateVector(0)
        # # # Custom logic here (e.g., penalties, bonuses)
        # reward = -1.0 * np.linalg.norm(np.array([0, 0, 1]) - state[0:3]) # Example: distance to target
        # return reward
        # state = self._getDroneStateVector(0)
        # pos = state[0:3]

        # distance = np.linalg.norm(pos - self.goal)

        # reward = -distance

        # if distance < self.goal_threshold:
        #     reward += 100   # big reward for success

        state = self._getDroneStateVector(0)
        pos = state[0:3]

        distance = np.linalg.norm(pos - self.goal)
        # print("distance")
        # print(distance)

        # reward = improvement (this is KEY)
        reward = 10*(self.prev_distance - distance)
        # reward = -1 * distance
        reward -= 0.1

        # reward -= 0.1 * distance
        # update for next step
        self.prev_distance = distance
        # bonus for reaching goal
        if distance < self.goal_threshold:
            reward += 200

        return reward
    
    # def _computeReward(self, state):

    #     pos = state[0:3]

    #     distance = np.linalg.norm(pos - self.goal)

    #     reward = -distance

    #     return reward
    
    def reset(self, seed=None, options=None):
        self.step_count = 0
        obs, info = super().reset(seed=seed)

        # random goal each episode
        self.goal = np.random.uniform(
            self.goal_min,
            self.goal_max
        )
        pos = self._getDroneStateVector(0)[0:3]
        self.prev_distance = np.linalg.norm(pos - self.goal)
        self.update_target_visual()
        # print("New Goal:", self.goal)

        return obs, info

def make_env():
    env = DQNVelocityEnv(gui=False)
    env = Monitor(env)
    return env



if __name__ == "__main__":

    env = DummyVecEnv([make_env]) #for printing out reward in training

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=100000,
        learning_starts=10000,
        batch_size=64,
        gamma=0.99,
        exploration_fraction=0.5,      # 🔥 explore longer
        exploration_initial_eps=1.0,   # full random start
        exploration_final_eps=0.4,     # more randomness at end
        verbose=1,
        tensorboard_log="./tensorboard/"
    )
    # model.learn(total_timesteps=500000, progress_bar=True)
    model.learn(
    total_timesteps=200000,
    progress_bar=True,
    callback=RewardPrinter()
)

    model.save("dqn_drone_velocity")