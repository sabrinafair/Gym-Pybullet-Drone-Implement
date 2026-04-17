import numpy as np
import gymnasium as gym
from gymnasium.spaces import Discrete
from stable_baselines3 import DQN

from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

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

        self.speed = 10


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
    
    def reset(self, seed=None, options=None):

        # random starting position around hover point
        self.INIT_XYZS = np.array([[ 
            np.random.uniform(-0.2,0.2),
            np.random.uniform(-0.2,0.2),
            np.random.uniform(0.8,1.2)
        ]])

        return super().reset(seed=seed)



def make_env():
    env = HoverDQNVelocityEnv(gui=False)
    env = Monitor(env)
    return env



if __name__ == "__main__":

    env = DummyVecEnv([make_env]) #for printing out reward in training

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=20000,
        learning_starts=10000,
        batch_size=64,
        gamma=0.99,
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