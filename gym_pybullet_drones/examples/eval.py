from stable_baselines3 import DQN
from env import DroneVelEnv

env = DroneVelEnv()
model = DQN.load("dqn_drone_vel_NEW")

obs, info = env.reset()
while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    # print(i, "dist =", info["distance"], "target =", info["target"])
    if terminated or truncated:
        print("Reached target!")
        obs, info = env.reset()

env.close()