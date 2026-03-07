import numpy as np
import gymnasium as gym
from gymnasium.spaces import Discrete
from stable_baselines3 import DQN

from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType


############################################################
# Discrete wrapper for DQN
############################################################

class HoverDQNEnv(HoverAviary):

    def __init__(self):

        super().__init__(

            obs=ObservationType.KIN,
            act=ActionType.RPM,
            gui=False
        )

        # 7 discrete actions
        self.action_space = Discrete(7)

        # base hover RPM (normalized)
        self.base = 0.5


    def reset(self, seed=None, options=None):

        obs, info = super().reset(seed=seed, options=options)

        self.current = np.ones(4) * self.base

        return obs, info


    def step(self, action):

        delta = 0.05

        rpm = self.current.copy()


        if action == 0:
            rpm += delta     # increase thrust

        elif action == 1:
            rpm -= delta     # decrease thrust

        elif action == 2:    # tilt forward
            rpm[0] += delta
            rpm[2] += delta
            rpm[1] -= delta
            rpm[3] -= delta

        elif action == 3:    # tilt backward
            rpm[0] -= delta
            rpm[2] -= delta
            rpm[1] += delta
            rpm[3] += delta

        elif action == 4:    # tilt left
            rpm[0] += delta
            rpm[1] += delta
            rpm[2] -= delta
            rpm[3] -= delta

        elif action == 5:    # tilt right
            rpm[0] -= delta
            rpm[1] -= delta
            rpm[2] += delta
            rpm[3] += delta

        elif action == 6:
            pass  # hover


        rpm = np.clip(rpm, 0, 1)

        self.current = rpm

        return super().step(rpm)


############################################################
# Train DQN
############################################################

if __name__ == "__main__":

    env = HoverDQNEnv()

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=100000,
        learning_starts=5000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=1000,
        verbose=1,
        tensorboard_log="./dqn_drone_tensorboard/"
    )

    model.learn(total_timesteps=300000)

    model.save("dqn_drone_hover")

    print("Training complete")