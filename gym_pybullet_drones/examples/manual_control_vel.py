import time
import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType

class KeyboardVelocityDrone(VelocityAviary):
    def __init__(self):
        super().__init__(
            obs=ObservationType.KIN,
            act=ActionType.VEL,
            gui=True
        )
        self.speed = 1.0  # max velocity in m/s

    def get_keyboard_action(self):
        keys = p.getKeyboardEvents()

        vx, vy, vz, yaw = 0, 0, 0, 0

        # forward/back
        if ord('w') in keys and keys[ord('w')] & p.KEY_IS_DOWN:
            vx = self.speed
        if ord('s') in keys and keys[ord('s')] & p.KEY_IS_DOWN:
            vx = -self.speed

        # left/right
        if ord('a') in keys and keys[ord('a')] & p.KEY_IS_DOWN:
            vy = self.speed
        if ord('d') in keys and keys[ord('d')] & p.KEY_IS_DOWN:
            vy = -self.speed

        # up/down
        if p.B3G_UP_ARROW in keys and keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN:
            vz = self.speed
        if p.B3G_DOWN_ARROW in keys and keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN:
            vz = -self.speed

        # hover (space)
        if ord(' ') in keys and keys[ord(' ')] & p.KEY_IS_DOWN:
            vx, vy, vz, yaw = 0, 0, 0, 0

        # return as [vx, vy, vz, yaw_rate] shape
        return np.array([[vx, vy, vz, yaw]])

def main():
    env = KeyboardVelocityDrone()

    obs, _ = env.reset()
    print("Controls:")
    print("W/S: forward/back")
    print("A/D: left/right")
    print("UP/DOWN arrows: up/down")
    print("SPACE: hover")

    while True:
        action = env.get_keyboard_action()
        obs, reward, terminated, truncated, info = env.step(action)
        xyz = obs[0][:3]
        vel = obs[0][3:6]
        print(f"INPUT ACTION: {action}")
        print(f"XYZ: {xyz}")
        print(f"VEL: {vel}")

        if terminated or truncated:
            obs, _ = env.reset()

        time.sleep(1/60)

if __name__ == "__main__":
    main()