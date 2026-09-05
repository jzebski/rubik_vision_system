import rtde_control
import rtde_io
import rtde_receive
import time
import numpy as np

from main import open_gripper_wb, close_gripper_wb, set_cube_physics

ROBOT_IP = "172.17.0.2"

# HOME_XYZ = [131, 328, 192.5]
# CUBE_XYZ = [131, 328, 58]
# TURN_XYZ = [-131, 328, 88]

POS_HOME = [-1.5708, -1.7453, -1.0472, -1.9199, 1.5708, 0]

POS_HOME_XYZ = [-0.131, -0.328, 0.1925, 2.2214, -2.2214, 0]
POS_CUBE = POS_HOME_XYZ.copy()
POS_CUBE[2] = 0.063

POS_GRAB_TOP_BEFORE = POS_HOME_XYZ.copy()
POS_GRAB_TOP_BEFORE[0] *= -1

POS_GRAB_TOP = POS_GRAB_TOP_BEFORE.copy()
POS_GRAB_TOP[2] = 0.093

POS_GRAB_FRONT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_RIGHT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_LEFT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_BACK_IN = [0, 0, 0, 0, 0, 0]

VELOCITY = 1
ACCELERATION = 0.5

rtde_io = rtde_io.RTDEIOInterface(ROBOT_IP)
rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)


def open_gripper(supervisor):
    rtde_io.setStandardDigitalOut(0, True)
    open_gripper_wb(supervisor, 0.0)


def close_gripper(supervisor):
    rtde_io.setStandardDigitalOut(0, False)
    close_gripper_wb(supervisor, 0.45)


def go_home(supervisor, motors, speed=VELOCITY, acceleration=ACCELERATION):
    moveJ_sync(supervisor, motors, POS_HOME, speed, acceleration)


def sync_step(supervisor, motors, time_step):
    act_q_rad = rtde_r.getActualQ()
    for motor, angle in zip(motors, act_q_rad):
        if motor is not None:
            motor.setPosition(angle)
    return supervisor.step(time_step)


def moveJ_sync(supervisor, motors, target_q, speed, accel, time_step=16):
    rtde_c.moveJ(target_q, speed, accel, True)
    time.sleep(0.05)
    while True:
        if sync_step(supervisor, motors, time_step) == -1:
            break

        curr_q = rtde_r.getActualQ()
        q_err = np.linalg.norm(np.array(target_q) - np.array(curr_q))

        if q_err < 0.005 and rtde_c.isSteady():
            break


def moveL_sync(supervisor, motors, target_pose, speed, accel, time_step=16, last_mov=False):
    rtde_c.moveL(target_pose, speed, accel, True)
    time.sleep(0.05)
    while True:
        if sync_step(supervisor, motors, time_step) == -1:
            break

        curr_pose = rtde_r.getActualTCPPose()
        pose_err = np.linalg.norm(np.array(target_pose[:3]) - np.array(curr_pose[:3]))
        ang_err = np.linalg.norm(np.array(target_pose[3:]) - np.array(curr_pose[3:]))

        if pose_err < 0.003 and ang_err < 0.05 and rtde_c.isSteady():
            break


def U(supervisor, motors, cube, speed=VELOCITY, acceleration=ACCELERATION):
    moveL_sync(supervisor, motors, POS_GRAB_TOP_BEFORE, speed, acceleration)
    moveL_sync(supervisor, motors, POS_GRAB_TOP, speed, acceleration)
    close_gripper(supervisor)

    moveL_sync(supervisor, motors, POS_GRAB_TOP_BEFORE, speed, acceleration, last_mov=True)
    moveL_sync(supervisor, motors, POS_HOME_XYZ, speed, acceleration)
    moveL_sync(supervisor, motors, POS_CUBE, speed, acceleration)

    set_cube_physics(supervisor, cube, en=False)
    curr_joints = rtde_r.getActualQ()
    curr_joints[5] += np.pi / 2
    moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)
    set_cube_physics(supervisor, cube, en=True)

    # act_pose = rtde_r.getActualTCPPose()
    # target_pose = POS_HOME_XYZ.copy()
    # target_pose[2] = act_pose[2]
    # moveL_sync(supervisor, motors, target_pose, speed, acceleration)

    open_gripper(supervisor)
    moveL_sync(supervisor, motors, POS_GRAB_TOP_BEFORE, speed, acceleration)


# def U(supervisor, cube_away, speed=VELOCITY, acceleration=ACCELERATION):
#     rtde_c.moveL(POS_GRAB_TOP_BEFORE, speed, acceleration)
#     rtde_c.moveL(POS_GRAB_TOP, speed, acceleration)
#     # close_gripper(supervisor)
#
#     rtde_c.moveL(POS_GRAB_TOP_BEFORE, speed, acceleration)
#     rtde_c.moveL(POS_HOME_XYZ, speed, acceleration)
#     rtde_c.moveL(POS_CUBE, speed, acceleration)
#     # open_gripper(supervisor)
#
#     act_pose = rtde_r.getActualTCPPose()
#     target_pose = POS_HOME_XYZ.copy()
#     target_pose[2] = act_pose[2]
#     rtde_c.moveL(target_pose, speed, acceleration)
#     rtde_c.moveL(POS_GRAB_TOP_BEFORE)
#
#     curr_joints = rtde_r.getActualQ()
#     curr_joints[5] += np.pi/2
#     rtde_c.moveJ(curr_joints, speed, acceleration)


def U_prim(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_HOME)
    rtde_c.moveL(POS_GRIP_TOP)
    close_gripper()

    curr_joints = rtde_c.getActualQ()
    curr_joints[5] -= np.pi/2  # -90 stopni w radianach
    rtde_c.moveJ(curr_joints, speed, acceleration)

    open_gripper()
    rtde_c.moveL(POS_ABOVE_CUBE)


def U2(speed=VELOCITY, acceleration=ACCELERATION):
    U(True, speed, acceleration)
    U(True, speed, acceleration)


def F(*args):
    pass


def F_prim(*args):
    pass


def F2(*args):
    F(*args)
    F(*args)


def R(*args):
    pass


def R_prim(*args):
    pass


def R2(*args):
    R(*args)
    R(*args)


def B(*args):
    pass


def B_prim(*args):
    pass


def B2(*args):
    U(*args)
    U(*args)


def L(*args):
    pass


def L_prim(*args):
    pass


def L2(*args):
    U(*args)
    U(*args)


def D(*args):
    pass


def D_prim(*args):
    pass


def D2(*args):
    U(*args)
    U(*args)
