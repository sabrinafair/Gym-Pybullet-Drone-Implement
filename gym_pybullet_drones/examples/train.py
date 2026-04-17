from stable_baselines3 import DQN
from env import DroneVelEnv

env = DroneVelEnv()

model = DQN(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=1e-3,
    buffer_size=50000,
    learning_starts=1000,
    batch_size=64,
)

model.learn(total_timesteps=100_000,
            progress_bar=True,
            )
model.save("dqn_drone_vel_NEW")
env.close()