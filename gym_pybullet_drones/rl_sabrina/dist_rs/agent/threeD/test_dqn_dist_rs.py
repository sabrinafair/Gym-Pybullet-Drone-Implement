import time
from stable_baselines3 import DQN

from gym_pybullet_drones.rl_sabrina.dist_rs.agent.threeD.train_dqn_dist_rs import DQNVelocityEnv




env = DQNVelocityEnv(gui=True)

model = DQN.load("models/dqn_drone_dist_rs")

obs, info = env.reset()

while True:

    action, _ = model.predict(obs, deterministic=True)

    obs, reward, terminated, truncated, info = env.step(action)
    # print("obs:", obs[:3])
    # print("action:", action)
    # print("reward:", reward)
    # print("done:", terminated)
    # print("------")
    time.sleep(1/240)
    if terminated or truncated:
        obs, info = env.reset()