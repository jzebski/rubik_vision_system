import time

import numpy as np
from rtde_config import rtde_c, rtde_r, rtde_i_o

from rubik_webots import open_gripper_wb, close_gripper_wb, set_cube_physics

POS_HOME = [-1.5708, -1.7453, -1.0472, -1.9199, 1.5708, 0]

offset_z = 0
cube_size = 0.056
border = 0.001
offset_rotate = 0.014
offset = 1.5*cube_size
offset_cam = offset_z


x_c = -0.131
x_n = 0.25
# x_n_left = x_n - offset
# x_n_left_in = x_n - border - offset_z
# x_n_right = x_n + offset
# x_n_right_in = x_n + border + offset_z
x_cam = -0.2

y = -0.328
y_c = y
# y_front = y - offset
# y_front_in = y + border + offset_z
y_back = y + offset
y_back_in = y + border + offset_z
y_cam = 0.4

z_up = 0.1925
z_floor = 0.058
z_min = z_floor + border
z_down_c = z_min + offset_z
z_down_n = z_down_c + cube_size/2
z_rotate = z_down_c + offset_rotate
z_next = z_floor + cube_size/2
z_cam = 0.5

r = (np.pi / 2) * np.sqrt(2)

rx_right =  -r
rz_right = r

rx_left = 0
ry_left = (np.pi / 2)
rz_left = 0

rx_front = 0
ry_front = 0
rz_front = 0

rx_back = 1.20733
ry_back = 1.20733
rz_back = -1.19883

rx = r
ry = -r

rx_1 = np.pi
rx_2 = r
ry_2 = -r
ry_3 = np.pi

POS_UP = [x_n, y, z_up, rx, -ry, 0]     # OK
POS_UP1 = [x_n, y, z_down_n, rx, -ry, 0]    # OK
# POS_UP2 = [x_n, y, z_up, 0, ry_front, rz_front]
# POS_UP3 = [x_n, y, z_up, rx_right, 0, rz_right]
POS_UP4 = [x_n, y, z_up, rx_back, ry_back, rz_back]
# POS_UP5 = [x_n, y, z_up, rx_left, 0, rz_left]

POS_UP_JOINT = [-0.5962, -2.0715, -0.5866, -2.0542, 1.5708, 2.5454]
POS_UP1_JOINT = [-0.5962, -1.9636, -1.2613, -1.4874, 1.5708, 2.5454]
# POS_UP2_JOINT = [x_n, y, z_up, 0, ry_front, rz_front]
# POS_UP3_JOINT = [x_n, y, z_up, rx_right, 0, rz_right]
POS_UP4_JOINT = [0.3197, -1.7280, -1.9808, -2.5744, 0.3127, 4.7195]
# POS_UP5_JOINT = [x_n, y, z_up, rx_left, 0, rz_left]

# POS_FRONT_UP = [x_n_front, y_front, z_up, rx_front, ry_front, rz_front]
# POS_RIGHT_UP = [x_n_right, y, z_up, rx_right, 0, rz_right]
POS_BACK_UP = [x_n, y_back, z_up, rx_back, ry_back, rz_back]    # OK
# POS_LEFT_UP = [x_n_left, y, z_up, rx_left, ry_left, rz_left]

POS_BACK_UP_JOINT = [0.6654, -1.7074, -2.0055, -2.5703, 0.6583, 4.7195]

# POS_FRONT_DOWN = [x_n_front, y_front, z_next, rx_front, ry_front, rz_front]
# POS_RIGHT_DOWN = [x_n_right, y, z_next, rx_right, 0, rz_right]
POS_BACK_DOWN = [x_n, y_back, z_next, rx_back, ry_back, rz_back]    # OK
# POS_LEFT_DOWN = [x_n_left, y, z_next, rx_left, ry_left, rz_left]

POS_BACK_DOWN_JOINT = [0.6654, -2.0876, -2.1777, -2.0179, 0.6583, 4.7195]

# POS_FRONT = [x_n, y_front_in, z_next, 0, ry_front, rz_front]
# POS_RIGHT = [x_n_right_in, y, z_next, rx_right, 0, rz_right]
POS_BACK = [x_n, y_back_in, z_next, rx_back, ry_back, rz_back]  # OK
# POS_LEFT = [x_n_left_in, y, z_next, rx_left, ry_left, rz_left]

POS_BACK_JOINT = [0.3241, -2.0989, -2.1518, -2.0326, 0.3170, 4.7195]

POS_ABOVE = [x_c, y_c, z_up, rx, -ry, 0]    # OK
POS_ABOVE1 = [x_c, y_c, z_up, rx_1, 0, 0]   # OK
POS_ABOVE2 = [x_c, y_c, z_up, rx_2, ry_2, 0]    # OK
POS_ABOVE3 = [x_c, y_c, z_up, 0, ry_3, 0]   # OK

POS_ABOVE_JOINT = [-1.5739, -1.7295, -1.1197, -1.8632, 1.5708, 1.5708]
POS_ABOVE1_JOINT = [-1.5739, -1.7295, -1.1197, -1.8632, 1.5708, 3.1416]
POS_ABOVE2_JOINT = [-1.5739, -1.7295, -1.1197, -1.8632, 1.5708, 4.7124]
POS_ABOVE3_JOINT = [-1.5739, -1.7295, -1.1197, -1.8632, 1.5708, 0]

POS_IN = [x_c, y_c, z_down_c, rx, -ry, 0]   # OK
POS_ROTATE = [x_c, y_c, z_rotate, rx, -ry, 0]   # OK

POS_IN_JOINT = [-1.5739, -1.7326, -1.7128, -1.2669, 1.5708, 1.5708]
POS_ROTATE_JOINT = [-1.5739, -1.7099, -1.6392, -1.3633, 1.5708, 1.5708]

POS_UPR = [x_n, y, z_up, rx_1, 0, 0]
POS_UPL = [x_n, y, z_up, 0, ry_3, 0]
POS_UPB = [x_n, y, z_up, rx_2, ry_2, 0]     # OK

POS_UPR_JOINT = [-0.5962, -2.0715, -0.5866, -2.0542, 1.5708, 4.1162]
POS_UPL_JOINT = [-0.5962, -2.0715, -0.5866, -2.0542, 1.5708, 0.9746]
POS_UPB_JOINT = [-0.5962, -2.0715, -0.5866, -2.0542, 1.5708, 5.6870]

POS_UP1R = [x_n, y, z_down_n, rx_1, 0, 0]
POS_UP1L = [x_n, y, z_down_n, 0, ry_3, 0]
POS_UP1B = [x_n, y, z_down_n, rx_2, ry_2, 0]    # OK

POS_UP1R_JOINT = [-0.5962, -1.9636, -1.2613, -1.4874, 1.5708, 4.1162]
POS_UP1L_JOINT = [-0.5962, -1.9636, -1.2613, -1.4874, 1.5708, 0.9746]
POS_UP1B_JOINT = [-0.5962, -1.9636, -1.2613, -1.4874, 1.5708, 5.6870]

POS_CAM_1 = [x_cam, y_cam - offset_cam, z_cam, 0, ry_back, rz_back]
POS_CAM_2 = [x_cam - offset_cam, y_cam, z_cam, rx_left, 0, rz_left]

VELOCITY = 2
ACCELERATION = 1


def open_gripper(supervisor):
    rtde_i_o.setStandardDigitalOut(0, True)
    open_gripper_wb(supervisor, 0.0)


def close_gripper(supervisor):
    rtde_i_o.setStandardDigitalOut(0, False)
    close_gripper_wb(supervisor, 0.48)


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

        if ((q_err < 0.05) or (6.33 > q_err > 6.28 ))  and rtde_c.isSteady():
            break


def moveL_sync(supervisor, motors, target_pose, speed, accel, time_step=16):
    rtde_c.moveL(target_pose, speed, accel, True)
    time.sleep(0.05)
    while True:
        if sync_step(supervisor, motors, time_step) == -1:
            break

        curr_pose = rtde_r.getActualTCPPose()
        pose_err = np.linalg.norm(np.array(target_pose[:3]) - np.array(curr_pose[:3]))
        ang_err = np.linalg.norm(np.array(target_pose[3:]) - np.array(curr_pose[3:]))

        if pose_err < 0.003 and ((ang_err < 0.05) or (6.33 > ang_err > 6.28 )) and rtde_c.isSteady():
            break


def U(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_U(supervisor, motors, cube, speed, accel)


def U_prim(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_U(supervisor, motors, cube, speed, accel, reverse=True)


def U2(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_U(supervisor, motors, cube, speed, accel, double=True)


def move_U(supervisor, motors, cube, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, move_joint=False):
    if not move_joint:
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ROTATE, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)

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

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)
        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveL_sync(supervisor, motors, next_pos, speed, acceleration)

        curr_joints = rtde_r.getActualQ()
        if reverse:
            curr_joints[5] += np.pi / 2
        elif double:
            curr_joints[5] -= np.pi
        else:
            curr_joints[5] -= np.pi / 2
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)

        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

    else:
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ROTATE_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)

        curr_joints = rtde_r.getActualQ()
        if reverse:
            curr_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3_JOINT
        elif double:
            curr_joints[5] += np.pi
            next_pos = POS_ABOVE2_JOINT
        else:
            curr_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1_JOINT

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)
        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveJ_sync(supervisor, motors, next_pos, speed, acceleration)

        curr_joints = rtde_r.getActualQ()
        if reverse:
            curr_joints[5] += np.pi / 2
        elif double:
            curr_joints[5] -= np.pi
        else:
            curr_joints[5] -= np.pi / 2
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)

        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)


def F(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_F(supervisor, motors, cube, speed, accel)


def F_prim(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_F(supervisor, motors, cube, speed, accel, reverse=True)


def F2(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_F(supervisor, motors, cube, speed, accel, double=True)


def move_F(supervisor, motors, cube, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, move_joint=False):
    if not move_joint:
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)
        close_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)

        moveL_sync(supervisor, motors, POS_UPB, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1B, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UPB, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        curr_joints = rtde_r.getActualQ()
        curr_joints[5] -= np.pi
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)

        moveL_sync(supervisor, motors, POS_BACK_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK_DOWN, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_UP4, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ROTATE, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveL_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

    else:
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)
        close_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)

        moveJ_sync(supervisor, motors, POS_UPB_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1B_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UPB_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        curr_joints = rtde_r.getActualQ()
        curr_joints[5] -= np.pi
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)

        moveJ_sync(supervisor, motors, POS_BACK_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_DOWN_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP4_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ROTATE_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3_JOINT
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2_JOINT
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1_JOINT

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveJ_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)


# ROTATION: 0, 0, -1, -1.5708;            0, 4.7124, 0
def R(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_R(supervisor, motors, cube, speed, accel)


def R_prim(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_R(supervisor, motors, cube, speed, accel, reverse=True)


def R2(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_R(supervisor, motors, cube, speed, accel, double=True)


def move_R(supervisor, motors, cube, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, move_joint=False):
    if not move_joint:
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)
        close_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)

        moveL_sync(supervisor, motors, POS_UPL, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1L, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UPL, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        curr_joints = rtde_r.getActualQ()
        curr_joints[5] += np.pi / 2
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)

        moveL_sync(supervisor, motors, POS_BACK_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK_DOWN, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_UP4, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ROTATE, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveL_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

    else:
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)
        close_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)

        moveJ_sync(supervisor, motors, POS_UPL_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1L_JOINT, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        curr_joints = rtde_r.getActualQ()
        curr_joints[5] += (np.pi / 2)
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)

        moveJ_sync(supervisor, motors, POS_BACK_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_DOWN_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP4_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ROTATE_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3_JOINT
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2_JOINT
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1_JOINT

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveJ_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)


# Chwytak na tylną ściankę: rx, ry, rz = [1.20733, 1.20733, -1.19883]
def B(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_B(supervisor, motors, cube, speed, accel)


def B_prim(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_B(supervisor, motors, cube, speed, accel, reverse=True)


def B2(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_B(supervisor, motors, cube, speed, accel, double=True)


def move_B(supervisor, motors, cube, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, move_joint=False):
    if not move_joint:
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK_DOWN, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_UP4, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ROTATE, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveL_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

    else:
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_DOWN_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP4_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ROTATE_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3_JOINT
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2_JOINT
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1_JOINT

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveJ_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)


# Chwytak na lewą ściankę: rx, ry, rz = [0, 1.5708, 0]
def L(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_L(supervisor, motors, cube, speed, accel)


def L_prim(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_L(supervisor, motors, cube, speed, accel, reverse=True)


def L2(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_L(supervisor, motors, cube, speed, accel, double=True)


def move_L(supervisor, motors, cube, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, move_joint=True):
    if not move_joint:
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)
        close_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)

        moveL_sync(supervisor, motors, POS_UPR, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1R, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UPR, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        curr_joints = rtde_r.getActualQ()
        curr_joints[5] -= np.pi / 2
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)

        moveL_sync(supervisor, motors, POS_BACK_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK_DOWN, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_UP4, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ROTATE, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveL_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

    else:
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)
        close_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)

        moveJ_sync(supervisor, motors, POS_UPR_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1R_JOINT, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UPR_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        curr_joints = rtde_r.getActualQ()
        curr_joints[5] -= (np.pi / 2)
        moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)

        moveJ_sync(supervisor, motors, POS_BACK_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_DOWN_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP4_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ROTATE_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3_JOINT
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2_JOINT
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1_JOINT

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveJ_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)


def D(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_D(supervisor, motors, cube, speed, accel)


def D_prim(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_D(supervisor, motors, cube, speed, accel, reverse=True)


def D2(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_D(supervisor, motors, cube, speed, accel, double=True)


def move_D(supervisor, motors, cube, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, move_joint=False):
    if not move_joint:
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK_DOWN, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_UP4, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        moveL_sync(supervisor, motors, POS_BACK_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK_DOWN, speed, acceleration)
        moveL_sync(supervisor, motors, POS_BACK, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_UP4, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ROTATE, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveL_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
        close_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

    else:
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_DOWN_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP4_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)

        moveJ_sync(supervisor, motors, POS_BACK_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_DOWN_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_BACK_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP4_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ROTATE_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
        close_gripper(supervisor)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE3_JOINT
        elif double:
            cur_joints[5] += np.pi
            next_pos = POS_ABOVE2_JOINT
        else:
            cur_joints[5] += np.pi / 2
            next_pos = POS_ABOVE1_JOINT

        set_cube_physics(supervisor, cube, en=False)
        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)

        open_gripper(supervisor)
        set_cube_physics(supervisor, cube, en=True)

        moveJ_sync(supervisor, motors, next_pos, speed, acceleration)
        cur_joints = rtde_r.getActualQ()
        if reverse:
            cur_joints[5] += np.pi / 2
        elif double:
            cur_joints[5] -= np.pi
        else:
            cur_joints[5] -= np.pi / 2

        moveJ_sync(supervisor, motors, cur_joints, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)

        set_cube_physics(supervisor, cube, en=False)
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        set_cube_physics(supervisor, cube, en=True)
