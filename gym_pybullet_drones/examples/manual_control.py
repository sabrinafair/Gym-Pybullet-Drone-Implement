import numpy as np
import time
import pybullet as p

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import DroneModel


# W → forward
# S → backward
# A → left
# D → right
# UP Arrow → up
# DOWN Arrow → down
SPEED = 0.5

def get_velocity():
    keys = p.getKeyboardEvents()

    # vx, vy, vz = 0, 0, 0
    target_vel = np.zeros(3)

    # forward/back
    if ord('w') in keys and keys[ord('w')] & p.KEY_IS_DOWN:
        target_vel[0] = SPEED
    if ord('s') in keys and keys[ord('s')] & p.KEY_IS_DOWN:
        target_vel[0] = -SPEED

    # left/right
    if ord('a') in keys and keys[ord('a')] & p.KEY_IS_DOWN:
        target_vel[1] = SPEED
    if ord('d') in keys and keys[ord('d')] & p.KEY_IS_DOWN:
        target_vel[1] = -SPEED

    # up/down arrows
    if p.B3G_UP_ARROW in keys and keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN:
        target_vel[2] = SPEED
    if p.B3G_DOWN_ARROW in keys and keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN:
        target_vel[2] = -SPEED

    return target_vel

def main():

    #### SETTINGS ###############################################
    NUM_DRONES = 2

    INIT_XYZS = np.array([[i, 0, 0.2] for i in range(NUM_DRONES)])

    # TARGET_POS = np.array([0.5, 0.5, 1.0])
    HORIZON = 0.3
    # TARGET_POS = cur_pos + get_velocity() * horizon
    CTRL_FREQ = 48

    #############################################################
    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=NUM_DRONES,
        initial_xyzs=INIT_XYZS,
        gui=True,
        ctrl_freq=CTRL_FREQ
    )

    controllers = [
        DSLPIDControl(drone_model=DroneModel.CF2X)
        for _ in range(NUM_DRONES)
    ]

    obs, info = env.reset()

    print("Controls:")
    print("W/S: forward/back")
    print("A/D: left/right")
    print("UP/DOWN arrows: up/down")
    print("SPACE: hover")

    while True:
        action = np.zeros((NUM_DRONES, 4))

        for i in range(NUM_DRONES):

            state = obs[i]

            cur_pos = state[0:3]
            cur_quat = state[3:7]
            cur_vel = state[10:13]
            cur_ang_vel = state[13:16]

            TARGET_POS = cur_pos + get_velocity() * HORIZON

            rpm, pos_e, yaw_e = controllers[i].computeControl(
                control_timestep=1/CTRL_FREQ,
                cur_pos=cur_pos,
                cur_quat=cur_quat,
                cur_vel=cur_vel,
                cur_ang_vel=cur_ang_vel,
                target_pos=TARGET_POS
            )

            action[i, :] = rpm

            print(f"Drone {i} | Pos {cur_pos} | Error {pos_e}")

        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            obs, info = env.reset()
            # target_body = create_target_visual(TARGET_POS)

        time.sleep(1/CTRL_FREQ)


if __name__ == "__main__":
    main()