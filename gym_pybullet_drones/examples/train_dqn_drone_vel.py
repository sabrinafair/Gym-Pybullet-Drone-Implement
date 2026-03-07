import numpy as np
import gymnasium as gym
from gymnasium.spaces import Discrete
from stable_baselines3 import DQN

from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType


############################################################
# DISCRETE VELOCITY ENV
############################################################

class HoverDQNVelocityEnv(HoverAviary):

    def __init__(self, gui=False):

        super().__init__(
            obs=ObservationType.KIN,
            act=ActionType.VEL,   # KEY CHANGE
            gui=gui
        )

        # 7 discrete velocity actions
        self.action_space = Discrete(7)

        self.speed = 1


    def step(self, action):

        vx, vy, vz, yaw = 0, 0, 0, 0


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


        # vel_action = np.array([vx, vy, vz, yaw])
        vel_action = np.array([[vx, vy, vz, yaw]])

        return super().step(vel_action)

if __name__ == "__main__":

    env = HoverDQNVelocityEnv(gui=False)

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=100000,
        learning_starts=2000,
        batch_size=64,
        gamma=0.99,
        verbose=1,
        tensorboard_log="./tensorboard/"
    )

    model.learn(total_timesteps=500000, progress_bar=True)

    model.save("dqn_drone_velocity")