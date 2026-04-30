import os
from stable_baselines3 import DQN
from env import DroneVelEnv

log_dir = "logs"
tb_dir = "tb_logs"

env = DroneVelEnv()
# model = DQN.load("dqn_drone_vel_NEW")
model = DQN.load(os.path.join(log_dir, "dqn_drone_model"))

obs, info = env.reset()
while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    # print(i, "dist =", info["distance"], "target =", info["target"])
    if terminated or truncated:
        print("Reached target!")
        obs, info = env.reset()

env.close()