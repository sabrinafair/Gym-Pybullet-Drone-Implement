from csv import writer
import csv
import os

from gymnasium import spaces
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Discrete
from stable_baselines3 import DQN

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import DroneModel, ObservationType, ActionType

from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import pybullet as p
############################################################
# DISCRETE VELOCITY ENV
############################################################
#### SETTINGS ###############################################
NUM_DRONES = 1

INIT_XYZS = np.array([[i, 0, 0.2] for i in range(NUM_DRONES)])

HORIZON = 0.3
CTRL_FREQ = 48

MAX_STEPS = 500

X_INDEX = 0
Y_INDEX = 1
Z_INDEX = 2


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


class CSVLoggerCallback(BaseCallback):
    def __init__(self, filename="training_metrics.csv", verbose=0):
        super().__init__(verbose)

        self.csv_file = open(filename, "w", newline="")
        self.writer = csv.writer(self.csv_file)

        self.writer.writerow([
            "episode",
            "total_reward",
            "episode_length",
            "final_distance",
            "success"
        ])

        self.episode_num = 0

    def _on_step(self) -> bool:

        infos = self.locals["infos"]

        for info in infos:

            if "episode" in info:
                self.episode_num += 1

                episode_reward = info["episode"]["r"]
                episode_length = info["episode"]["l"]

                final_distance = info.get("distance", None)
                success = info.get("is_success", 0)

                self.writer.writerow([
                    self.episode_num,
                    episode_reward,
                    episode_length,
                    final_distance,
                    success
                ])

                self.csv_file.flush()

        return True

    def _on_training_end(self):
        self.csv_file.close()

class DQNVelocityEnv(CtrlAviary):

    def __init__(self, gui=False):
        # bounds for random goal
        self.target_id = None
        self.goal_min = np.array([-0.6, 0, 0.7])
        self.goal_max = np.array([0.6, 0, 1.2])
        self.goal = None

        # distance threshold for success
        self.goal_threshold = 0.2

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
        self.action_space = Discrete(5)

        self.speed = 0.5

        self.controllers = [
        DSLPIDControl(drone_model=DroneModel.CF2X)
        for _ in range(NUM_DRONES)
        ]


        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32
        )
        obs, info = self.reset()

        # self.state = obs[0]
        self.state = self._getDroneStateVector(0) #0 is to get the first drone, update when implementing multidrone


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
        #     vy = self.speed     # left

        # elif action == 5:
        #     vy = -self.speed    # right

        # elif action == 6:
            pass                # hover

        vel_action = np.array([vx, vy, vz])

        state = self._getDroneStateVector(0)

        cur_pos = state[0:3]
        cur_quat = state[3:7]
        cur_vel = state[10:13]
        cur_ang_vel = state[13:16]

        TARGET_POS = cur_pos + vel_action * HORIZON #to only move a small amount each step as to keep steady  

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
        self.state = self._getDroneStateVector(0)

        #REWARD
        pos = self.state[0:3]
        vel = self.state[10:13]

        distance = np.linalg.norm(pos - self.goal) 
        #use reward = -(pos_x - goal_x)^2  -(pos_y - goal_y)^2

        progress = self.prev_distance - distance
        reward = -(pos[X_INDEX] - self.goal[X_INDEX])**2 - (pos[Z_INDEX] - self.goal[Z_INDEX])**2
        reward += progress
        # reward = 5.0 * progress - 0.2 * distance - 0.05

        # print("distsquared:")
        # print(reward)
        # print("progress:")
        # print(progress)

        # update for next step
        self.prev_distance = distance

        # bonus for reaching goal
        if distance < self.goal_threshold:
            reward += 50


        #OBS
        obs = np.hstack([pos, vel, self.goal - pos])


        #SAVE DATA
        # self.episode_reward += reward

        # self.distances.append(distance)
        # self.progresses.append(progress)

        return obs, reward, terminated, truncated, info


    def _computeTerminated(self):

        state = self._getDroneStateVector(0)
        pos = state[0:3]

        distance = np.linalg.norm(pos - self.goal)

        if distance < self.goal_threshold:
            self.success = True
            return True
        
        # if self.step_count >= MAX_STEPS:
        #     return True

        return False
    
    def _computeTruncated(self):

        if self.step_count >= MAX_STEPS:
            self.success = False
            return True

        return False
    
    def reset(self, seed=None, options=None):
        
        self.step_count = 0
        obs, info = super().reset(seed=seed)

        # random goal each episode
        self.goal = np.random.uniform(
            self.goal_min,
            self.goal_max
        )
        
        currState = self._getDroneStateVector(0)
        pos = currState[0:3]
        vel = currState[10:13]

        obs = np.hstack([pos, vel, self.goal - pos])

        self.prev_distance = np.linalg.norm(pos - self.goal)
        self.update_target_visual()

        return obs, info

def make_env():
    env = DQNVelocityEnv(gui=False)
    env = Monitor(env)
    return env



if __name__ == "__main__":
    training_metrics = open("training_metrics.csv", "w", newline="")
    writer = csv.writer(training_metrics)

    writer.writerow([
        "episode",
        "total_reward",
        "episode_length",
        "final_distance",
        "success"
    ])

    env = DummyVecEnv([make_env]) #for printing out reward in training
    reward_callback = RewardPrinter()
    csv_callback = CSVLoggerCallback()

    callbacks = CallbackList([
        reward_callback,
        csv_callback
    ])
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4, #how fast the network updates its weights each step
        buffer_size=100000, #number of past experiences stored for replay
        learning_starts=5000, #number of steps before training begins (fill buffer first)
        batch_size=64, #number of samples used per training update
        gamma=0.99, #how much future rewards are valued vs immediate reward
        exploration_fraction=0.3, #fraction of training over which exploration decays, exploy longer
        exploration_initial_eps=1.0, # full random start, starting probability of taking random actions
        exploration_final_eps=0.05, # some randomness at end, final (minimum) probability of random actions
        verbose=1,
        tensorboard_log="./tensorboard/"
    )
    model.learn(
    total_timesteps=200000,
    progress_bar=True,
    callback=callbacks
)

    model.save("/models/dqn_drone_dist_rs")
    training_metrics.close()