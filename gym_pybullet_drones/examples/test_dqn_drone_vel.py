import time
from stable_baselines3 import DQN
from train_dqn_drone_vel import HoverDQNVelocityEnv


env = HoverDQNVelocityEnv(gui=True)

model = DQN.load("dqn_drone_velocity")

obs, info = env.reset()

while True:

    action, _ = model.predict(obs, deterministic=True)
    # print("action:", action)
    # print("pos:", obs[0][0:3])

    obs, reward, terminated, truncated, info = env.step(action)
    print("obs:", obs[0][:3])
    print("action:", action)
    print("reward:", reward)
    print("done:", terminated)
    print("------")
    time.sleep(1/240)