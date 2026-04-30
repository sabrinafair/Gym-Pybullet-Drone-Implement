import os
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

from env import DroneVelEnv

log_dir = "logs"
tb_dir = "tb_logs"

os.makedirs(log_dir, exist_ok=True)
os.makedirs(tb_dir, exist_ok=True)

env = Monitor(DroneVelEnv(gui=True), filename=os.path.join(log_dir, "train_monitor.csv"))

# env = DroneVelEnv()

model = DQN(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log=tb_dir,
    learning_rate=1e-3,
    buffer_size=50000,
    learning_starts=1000,
    batch_size=64,
)

eval_callback = EvalCallback(
    env,
    best_model_save_path="./logs/",
    log_path="./logs/",
    eval_freq=1000, # Evaluate every 1000 steps
    n_eval_episodes=5,
    deterministic=True,
    verbose=1
)

model.learn(total_timesteps=100_000,
            progress_bar=True,
            callback=eval_callback,
            tb_log_name="dqn_drone"
            )

model.save(os.path.join(log_dir, "dqn_drone_model"))
env.close()