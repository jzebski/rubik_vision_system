import doctest
import time
import numpy as np
from rtde_config import rtde_c, rtde_r, rtde_i_o


POS_HOME = [-1.5708, -1.7453, -1.0472, -1.9199, 1.5708, 0]

# POS_HOME_XYZ = [-0.131, -0.328, 0.1925, 2.2214, -2.2214, 0]
# POS_CUBE = POS_HOME_XYZ.copy()
# POS_CUBE[2] = 0.063
#
# POS_GRAB_TOP_BEFORE = POS_HOME_XYZ.copy()
# POS_GRAB_TOP_BEFORE[0] *= -1
#
# POS_GRAB_TOP = POS_GRAB_TOP_BEFORE.copy()
# POS_GRAB_TOP[2] = 0.093


offset_z = 0.005
cube_size = 0.056
border = 0.005
offset_rotate = 0.008

x_c = -0.131
x_n = -x_c

y = -0.328

z_up = 0.1925
z_floor = 0.058
z_min = z_floor + border
z_down_c = z_min + offset_z
z_down_n = z_down_c + cube_size/2
z_rotate = z_down_c + offset_rotate

r = (np.pi / 2) * np.sqrt(2)

rx = r
ry = -r

rx_1 = np.pi
rx_2 = r
ry_2 = -r
ry_3 = np.pi


POS_UP = [x_n, y, z_up, rx, -ry, 0]
POS_UP1 = [x_n, y, z_down_n, rx, -ry, 0]

POS_ABOVE = [x_c, y, z_up, rx, -ry, 0]
POS_ABOVE1 = [x_c, y, z_up, rx_1, 0, 0]
POS_ABOVE2 = [x_c, y, z_up, rx_2, ry_2, 0]
POS_ABOVE3 = [x_c, y, z_up, 0, ry_3, 0]

POS_IN = [x_c, y, z_down_c, rx, -ry, 0]
POS_ROTATE = [x_c, y, z_rotate, rx, -ry, 0]


VELOCITY = 1
ACCELERATION = 0.5


def open_gripper():
    rtde_i_o.setStandardDigitalOut(0, True)


def close_gripper():
    rtde_i_o.setStandardDigitalOut(0, False)


def go_home(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_HOME, speed, acceleration)


def U(speed=VELOCITY, acceleration=ACCELERATION):
    moves_U(speed, acceleration)


def U_prim(speed=VELOCITY, acceleration=ACCELERATION):
    moves_U(speed, acceleration, reverse=True)


def U2(speed=VELOCITY, acceleration=ACCELERATION):
    moves_U(speed, acceleration, double=True)


def moves_U(speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False):
    rtde_c.moveL(POS_UP, speed, acceleration)
    rtde_c.moveL(POS_UP1, speed, acceleration)
    close_gripper()

    rtde_c.moveL(POS_UP, speed, acceleration)
    rtde_c.moveL(POS_ABOVE, speed, acceleration)
    rtde_c.moveL(POS_IN, speed, acceleration)
    open_gripper()

    rtde_c.moveL(POS_ROTATE, speed, acceleration)
    close_gripper()

    curr_joints = rtde_r.getActualQ()
    if reverse:
        curr_joints[5] -= np.pi / 2
        next_pos = POS_ABOVE3
    elif double:
        curr_joints[5] += np.pi
        next_pos = POS_ABOVE2
    else:
        curr_joints[5] += np.pi / 2
        next_pos = POS_ABOVE1

    rtde_c.moveJ(curr_joints, speed, acceleration)
    open_gripper()

    rtde_c.moveL(next_pos, speed, acceleration)
    curr_joints = rtde_r.getActualQ()
    if reverse:
        curr_joints[5] += np.pi / 2
    elif double:
        curr_joints[5] -= np.pi
    else:
        curr_joints[5] -= np.pi / 2
    rtde_c.moveJ(curr_joints, speed, acceleration)
    rtde_c.moveL(POS_IN, speed, acceleration)
    close_gripper()

    rtde_c.moveL(POS_ABOVE, speed, acceleration)
    rtde_c.moveL(POS_UP, speed, acceleration)

    rtde_c.moveL(POS_UP1, speed, acceleration)
    open_gripper()
    rtde_c.moveL(POS_UP, speed, acceleration)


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


def F(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def F_prim(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def F2(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def R(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def R_prim(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def R2(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def B(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def B_prim(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def B2(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def L(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def L_prim(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def L2(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def D(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def D_prim(speed=VELOCITY, acceleration=ACCELERATION):
    pass


def D2(speed=VELOCITY, acceleration=ACCELERATION):
    pass
