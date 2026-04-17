import time
import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl

def create_target_visual(target_pos):
    target_visual = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=0.08,
        rgbaColor=[1, 0, 0, 1]   # red
    )
    return p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=target_visual,
        basePosition=target_pos
    )

def main():

    #### SETTINGS ###############################################
    NUM_DRONES = 1

    INIT_XYZS = np.array([[i, 0, 0.2] for i in range(NUM_DRONES)])

    TARGET_POS = np.array([0.5, 0.5, 1.0])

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

    print("Target:", TARGET_POS)
    target_body = create_target_visual(TARGET_POS)  #making the target more obvious

    while True:

        action = np.zeros((NUM_DRONES, 4))

        for i in range(NUM_DRONES):

            state = obs[i]

            cur_pos = state[0:3]
            cur_quat = state[3:7]
            cur_vel = state[10:13]
            cur_ang_vel = state[13:16]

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
            target_body = create_target_visual(TARGET_POS)

        time.sleep(1/CTRL_FREQ)


if __name__ == "__main__":
    main()