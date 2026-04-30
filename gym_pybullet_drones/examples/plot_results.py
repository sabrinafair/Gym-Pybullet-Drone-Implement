import os
import pandas as pd
import matplotlib.pyplot as plt


LOG_DIR = "logs"
MONITOR_FILE = os.path.join(LOG_DIR, "train_monitor.csv")
TEST_FILE = "test_results.csv"
OUT_DIR = "plots"


def make_dir():
    os.makedirs(OUT_DIR, exist_ok=True)


def plot_training_reward_and_length():
    # Monitor CSV has one metadata row at the top
    df = pd.read_csv(MONITOR_FILE, skiprows=1)

    # reward per episode
    plt.figure()
    plt.plot(df.index, df["r"])
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Training: Total Reward per Episode")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_reward.png"))
    plt.close()

    # episode length
    plt.figure()
    plt.plot(df.index, df["l"])
    plt.xlabel("Episode")
    plt.ylabel("Episode Length")
    plt.title("Training: Episode Length")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_episode_length.png"))
    plt.close()


def plot_test_success_and_distance():
    df = pd.read_csv(TEST_FILE)

    # optional smoothing
    window = 10
    if len(df) >= window:
        df["success_smooth"] = df["success"].rolling(window).mean()
        df["distance_smooth"] = df["final_distance"].rolling(window).mean()
    else:
        df["success_smooth"] = df["success"]
        df["distance_smooth"] = df["final_distance"]

    # success rate
    plt.figure()
    plt.plot(df["episode"], df["success_smooth"])
    plt.xlabel("Episode")
    plt.ylabel("Success Rate")
    plt.title("Testing: Success Rate")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "test_success_rate.png"))
    plt.close()

    # distance
    plt.figure()
    plt.plot(df["episode"], df["distance_smooth"])
    plt.xlabel("Episode")
    plt.ylabel("Final Distance to Target")
    plt.title("Testing: Final Distance")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "test_final_distance.png"))
    plt.close()


def main():
    make_dir()

    if os.path.exists(MONITOR_FILE):
        plot_training_reward_and_length()
        print(f"Saved training plots from {MONITOR_FILE}")
    else:
        print(f"Missing file: {MONITOR_FILE}")

    if os.path.exists(TEST_FILE):
        plot_test_success_and_distance()
        print(f"Saved test plots from {TEST_FILE}")
    else:
        print(f"Missing file: {TEST_FILE}")

    print(f"Plots saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()