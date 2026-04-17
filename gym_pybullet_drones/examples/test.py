from env import DroneVelEnv

env = DroneVelEnv()
obs, info = env.reset()

for i in range(200):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(i, reward, env.target_pos)
    if terminated or truncated:
        obs, info = env.reset()

env.close()