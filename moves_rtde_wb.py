import time
import numpy as np
from rtde_config import rtde_c, rtde_r, rtde_i_o

from rubik_webots import open_gripper_wb, close_gripper_wb, set_cube_physics

POS_HOME = [-1.5708, -1.7453, -1.0472, -1.9199, 1.5708, 0]

offset_z = 0.005
cube_size = 0.056
border = 0.005
offset_rotate = 0.038
offset = 2.5*cube_size
offset_cam = offset_z

x_c = -0.135  # -0.131
x_n = -x_c + 0.143
x_n_front = x_n - 0.075

x_n_left = x_n - offset
x_n_left_in = x_n - border - offset_z
x_n_right = x_n + offset
x_n_right_in = x_n + border + offset_z
x_cam = -0.2

y = -0.484     # -0.328
y_c = -0.542
y_front = y + offset - 0.2
y_front_in = y + border + offset_z
y_back = y - offset
y_back_in = y - border - offset_z
y_cam = 0.4

z_up = 0.4156  # 0.1925
z_floor = 0.18   #0.058
z_min = z_floor + border
z_down_c = z_min + offset_z - 0.005
z_down_n = z_down_c + cube_size/2 + 0.012
z_rotate = z_down_c + offset_rotate
z_next = z_floor + cube_size/2 - 0.05
z_cam = 0.5

r = (np.pi / 2) * np.sqrt(2)

rx_right =  -r
rz_right = r
rx_left = r
rz_left = r

rx_front = 0
ry_front = 1.5708
rz_front = 0
ry_back = r
rz_back = r

rx = r
ry = -r

rx_1 = np.pi
rx_2 = r
ry_2 = -r
ry_3 = np.pi

POS_UP = [x_n, y, z_up, rx, -ry, 0]     # OK
POS_UP1 = [x_n, y, z_down_n + 0.01, rx, -ry, 0]    # OK
POS_UP2 = [x_n, y, z_up, 0, ry_front, rz_front]
POS_UP3 = [x_n, y, z_up, rx_right, 0, rz_right]
POS_UP4 = [x_n, y, z_up, 0, ry_back, rz_back]
POS_UP5 = [x_n, y, z_up, rx_left, 0, rz_left]

POS_UP_JOINT = [-0.8083, -1.7285, -1.1209, -1.8630, 1.5708, 2.3333]
POS_UP1_JOINT = [-0.8083, -1.7035, -1.6153, -1.3935, 1.5708, 2.3333]
# POS_UP2_JOINT = [x_n, y, z_up, 0, ry_front, rz_front]
# POS_UP3_JOINT = [x_n, y, z_up, rx_right, 0, rz_right]
# POS_UP4_JOINT = [x_n, y, z_up, 0, ry_back, rz_back]
# POS_UP5_JOINT = [x_n, y, z_up, rx_left, 0, rz_left]

POS_FRONT_UP = [x_n_front, y_front, z_up, rx_front, ry_front, rz_front]
POS_RIGHT_UP = [x_n_right, y, z_up, rx_right, 0, rz_right]
POS_BACK_UP = [x_n, y_back, z_up, 0, ry_back, rz_back]
POS_LEFT_UP = [x_n_left, y, z_up, rx_left, 0, rz_left]

POS_FRONT_UP_JOINT = [-1.7, -1.8960, -1.3776, -2.3347, 3, -0.894]

POS_FRONT_DOWN = [x_n_front, y_front, z_next, rx_front, ry_front, rz_front]
POS_RIGHT_DOWN = [x_n_right, y, z_next, rx_right, 0, rz_right]
POS_BACK_DOWN = [x_n, y_back, z_next, 0, ry_back, rz_back]
POS_LEFT_DOWN = [x_n_left, y, z_next, rx_left, 0, rz_left]

POS_FRONT = [x_n, y_front_in, z_next, 0, ry_front, rz_front]
POS_RIGHT = [x_n_right_in, y, z_next, rx_right, 0, rz_right]
POS_BACK = [x_n, y_back_in, z_next, 0, ry_back, rz_back]
POS_LEFT = [x_n_left_in, y, z_next, rx_left, 0, rz_left]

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
POS_UPB = [x_n, y, z_up, rx_2, ry_2, 0]

POS_UP1R = [x_n, y, z_down_n, rx_1, 0, 0]
POS_UP1L = [x_n, y, z_down_n, 0, ry_3, 0]
POS_UP1B = [x_n, y, z_down_n, rx_2, ry_2, 0]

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
        open_gripper(supervisor)

        moveL_sync(supervisor, motors, POS_ROTATE, speed, acceleration)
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
        print("POS_ABOVE_: ", rtde_r.getActualQ())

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
        open_gripper(supervisor)
        moveL_sync(supervisor, motors, POS_UP, speed, acceleration)

    else:
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_UP1_JOINT, speed, acceleration)
        close_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_ABOVE_JOINT, speed, acceleration)
        moveJ_sync(supervisor, motors, POS_IN_JOINT, speed, acceleration)
        open_gripper(supervisor)

        moveJ_sync(supervisor, motors, POS_ROTATE_JOINT, speed, acceleration)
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
        print("POS_ABOVE_: ", rtde_r.getActualQ())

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
        open_gripper(supervisor)
        moveJ_sync(supervisor, motors, POS_UP_JOINT, speed, acceleration)


def F(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_F(supervisor, motors, cube, speed, accel)


def F_prim(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_F(supervisor, motors, cube, speed, accel, reverse=True)


def F2(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    move_F(supervisor, motors, cube, speed, accel, double=True)


def move_F(supervisor, motors, cube, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, move_joints=False):
    moveL_sync(supervisor, motors, POS_UP, speed, acceleration)
    moveL_sync(supervisor, motors, POS_UP1, speed, acceleration)
    close_gripper(supervisor)
    moveL_sync(supervisor, motors, POS_UP, speed, acceleration)

    moveL_sync(supervisor, motors, POS_UPB, speed, acceleration)
    moveL_sync(supervisor, motors, POS_UP1B, speed, acceleration)
    open_gripper(supervisor)
    moveL_sync(supervisor, motors, POS_UPB, speed, acceleration)

    curr_joints = rtde_r.getActualQ()
    curr_joints[5] -= np.pi
    moveJ_sync(supervisor, motors, curr_joints, speed, acceleration)

    moveJ_sync(supervisor, motors, POS_FRONT_UP_JOINT, speed, acceleration)
    # moveL_sync(supervisor, motors, POS_FRONT_DOWN, speed, acceleration)
    return
    moveL_sync(supervisor, motors, POS_FRONT, speed, acceleration)
    close_gripper(supervisor)

    moveL_sync(supervisor, motors, POS_UP2, speed, acceleration)
    moveL_sync(supervisor, motors, POS_ABOVE, speed, acceleration)
    moveL_sync(supervisor, motors, POS_IN, speed, acceleration)
    open_gripper(supervisor)

    moveL_sync(supervisor, motors, POS_ROTATE, speed, acceleration)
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
    print(rtde_r.getActualTCPPose())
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
    open_gripper(supervisor)
    moveL_sync(supervisor, motors, POS_UP, speed, acceleration)

# ROTATION: 0, 0, -1, -1.5708;            0, 4.7124, 0
def R(supervisor, motors, cube, speed=VELOCITY, accel=ACCELERATION):
    moveL_sync(supervisor, motors, [0.5, 0.5, 0.064, 0, 3.14, 0], speed, accel)
    moveL_sync(supervisor, motors, [-0.5, 0.5, 0.064, 0, 3.14, 0], speed, accel)
    moveL_sync(supervisor, motors, [-0.5, 0, 0.064, 0, 3.14, 0], speed, accel)
    moveL_sync(supervisor, motors, [-0.5, 0.5, 0.064, 0, 3.14, 0], speed, accel)
    moveL_sync(supervisor, motors, [0.5, 0.5, 0.064, 0, 3.14, 0], speed, accel)

    # moveL_sync(supervisor, motors, [-0.439, 0.206, 0.064, 0, 3.14, 0], speed, accel)
    # moveL_sync(supervisor, motors, [-0.277, 0.431, 0.064, 0, 3.14, 0], speed, accel)
    # moveL_sync(supervisor, motors, [-0.233, 0.205, 0.064, 0, 3.14, 0], speed, accel)


def R_prim(*args):
    pass


def R2(*args):
    R(*args)
    R(*args)

# 1.20733, 1.20733, -1.19883
def B(*args):
    pass


def B_prim(*args):
    pass


def B2(*args):
    U(*args)
    U(*args)

# 0, 1.5708, 0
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
