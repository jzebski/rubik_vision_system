import time

import numpy as np

from rtde_config import rtde_c, rtde_r, rtde_i_o

from rubik_vision_2 import glob_tiles_list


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

rx_left = 0
ry_left = (np.pi / 2)
rz_left = 0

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

VELOCITY = 1
ACCELERATION = 0.5


# FUNKCJA umożliwiająca otwarcie chwytaka
def open_gripper():
    rtde_i_o.setStandardDigitalOut(5, True)


def close_gripper():
    rtde_i_o.setStandardDigitalOut(5, False)


def go_home(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_HOME, speed, acceleration)


def start_move(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    if not joint_mode:
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)
        rtde_c.moveL(POS_UP1, speed, acceleration, async_mode)
        close_gripper()
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)

    else:
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration)
        rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration)
        close_gripper()
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration)


def grab_from_back(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    if not joint_mode:
        rtde_c.moveL(POS_BACK_UP, speed, acceleration, async_mode)
        rtde_c.moveL(POS_BACK_DOWN, speed, acceleration, async_mode)
        rtde_c.moveL(POS_BACK, speed, acceleration, async_mode)
        close_gripper()

        rtde_c.moveL(POS_UP4, speed, acceleration, async_mode)
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)

    else:
        rtde_c.moveJ(POS_BACK_UP_JOINT, speed, acceleration), async_mode
        rtde_c.moveJ(POS_BACK_DOWN_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_BACK_JOINT, speed, acceleration, async_mode)
        close_gripper()

        rtde_c.moveJ(POS_UP4_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)


def rotate_wall_to_back(wall, joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    pos_up_dict = {'F': POS_UPB, 'R': POS_UPL, 'L': POS_UPR}
    pos_down_dict = {'F': POS_UP1B, 'R': POS_UP1L, 'L': POS_UP1R}
    pos_up_joint_dict = {'F': POS_UPB_JOINT, 'R': POS_UPL_JOINT, 'L': POS_UPR_JOINT}
    pos_down_joint_dict = {'F': POS_UP1B_JOINT, 'R': POS_UP1L_JOINT, 'L': POS_UP1R_JOINT}
    angle_rotate_dict = {'F': (-np.pi), 'R': (np.pi/2), 'L': (-np.pi/2)}

    if not joint_mode:
        rtde_c.moveL(pos_up_dict[wall], speed, acceleration, async_mode)
        rtde_c.moveL(pos_down_dict[wall], speed, acceleration, async_mode)

        open_gripper()
        rtde_c.moveL(pos_up_dict[wall], speed, acceleration, async_mode)

    else:
        rtde_c.moveJ(pos_up_joint_dict, speed, acceleration, async_mode)
        rtde_c.moveJ(pos_down_joint_dict, speed, acceleration, async_mode)

        open_gripper()
        rtde_c.moveJ(pos_up_joint_dict, speed, acceleration, async_mode)

    curr_joints = rtde_r.getActualQ()
    curr_joints[5] = curr_joints[5] + angle_rotate_dict[wall]
    rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)


def rotate_and_come_back(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    if not joint_mode:
        rtde_c.moveL(POS_ABOVE, speed, acceleration, async_mode)
        rtde_c.moveL(POS_IN, speed, acceleration, async_mode)
        open_gripper()

        rtde_c.moveL(POS_ROTATE, speed, acceleration, async_mode)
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

        rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)
        open_gripper()

        rtde_c.moveL(next_pos, speed, acceleration, async_mode)
        curr_joints = rtde_r.getActualQ()
        if reverse:
            curr_joints[5] += np.pi / 2
        elif double:
            curr_joints[5] -= np.pi
        else:
            curr_joints[5] -= np.pi / 2
        rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)
        rtde_c.moveL(POS_IN, speed, acceleration, async_mode)
        close_gripper()

        rtde_c.moveL(POS_ABOVE, speed, acceleration, async_mode)
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)

        rtde_c.moveL(POS_UP1, speed, acceleration, async_mode)
        open_gripper()
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)

    else:
        rtde_c.moveJ(POS_ABOVE_JOINT, speed, acceleration)
        rtde_c.moveJ(POS_IN_JOINT, speed, acceleration)
        open_gripper()

        rtde_c.moveJ(POS_ROTATE_JOINT, speed, acceleration)
        close_gripper()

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

        rtde_c.moveJ(curr_joints, speed, acceleration)
        open_gripper()

        rtde_c.moveJ(next_pos, speed, acceleration)

        curr_joints = rtde_r.getActualQ()
        if reverse:
            curr_joints[5] += np.pi / 2
        elif double:
            curr_joints[5] -= np.pi
        else:
            curr_joints[5] -= np.pi / 2
        rtde_c.moveJ(curr_joints, speed, acceleration)
        rtde_c.moveJ(POS_IN_JOINT, speed, acceleration)
        close_gripper()

        rtde_c.moveJ(POS_ABOVE_JOINT, speed, acceleration)
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration)

        rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration)
        open_gripper()
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration)


def U(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_U(joint_mode, speed, accel, async_mode=async_mode)


def U_prim(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_U(joint_mode, speed, accel, reverse=True, async_mode=async_mode)


def U2(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_U(joint_mode, speed, accel, double=True, async_mode=async_mode)


def move_U(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    start_move(joint_mode, speed, acceleration, async_mode)
    rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)


def F(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_F(joint_mode, speed, accel, async_mode=async_mode)


def F_prim(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_F(joint_mode, speed, accel, reverse=True, async_mode=async_mode)


def F2(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_F(joint_mode, speed, accel, double=True, async_mode=async_mode)


def move_F(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    start_move(joint_mode, speed, acceleration, async_mode)
    rotate_wall_to_back('F', joint_mode, speed, acceleration, async_mode)
    grab_from_back(joint_mode, speed, acceleration, async_mode)
    rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)


def R(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_R(joint_mode, speed, accel, async_mode=async_mode)


def R_prim(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_R(joint_mode, speed, accel, reverse=True, async_mode=async_mode)


def R2(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_R(joint_mode, speed, accel, double=True, async_mode=async_mode)


def move_R(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    start_move(joint_mode, speed, acceleration, async_mode)
    rotate_wall_to_back('R', joint_mode, speed, acceleration, async_mode)
    grab_from_back(joint_mode, speed, acceleration, async_mode)
    rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)


def B(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_B(joint_mode, speed, accel, async_mode=async_mode)


def B_prim(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_B(joint_mode, speed, accel, reverse=True, async_mode=async_mode)


def B2(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_B(joint_mode, speed, accel, double=True, async_mode=async_mode)


def move_B(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    if not joint_mode:
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)
    else:
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    grab_from_back(joint_mode, speed, acceleration, async_mode)
    rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)


def L(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_L(joint_mode, speed, accel, async_mode=async_mode)


def L_prim(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_L(joint_mode, speed, accel, reverse=True, async_mode=async_mode)


def L2(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_L(joint_mode, speed, accel, double=True, async_mode=async_mode)


def move_L(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    start_move(joint_mode, speed, acceleration, async_mode)
    rotate_wall_to_back('L', joint_mode, speed, acceleration, async_mode)
    grab_from_back(joint_mode, speed, acceleration, async_mode)
    rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)


def D(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_D(joint_mode, speed, accel, async_mode=async_mode)


def D_prim(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_D(joint_mode, speed, accel, reverse=True, async_mode=async_mode)


def D2(joint_mode=False, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_D(joint_mode, speed, accel, double=True, async_mode=async_mode)


def move_D(joint_mode=False, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    if not joint_mode:
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)
        grab_from_back(joint_mode, speed, acceleration, async_mode)
        rtde_c.moveL(POS_UP1, speed, acceleration, async_mode)
        open_gripper()
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)

    else:
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
        grab_from_back(joint_mode, speed, acceleration, async_mode)
        rtde_c.moveL(POS_UP1_JOINT, speed, acceleration, async_mode)
        open_gripper()
        rtde_c.moveL(POS_UP_JOINT, speed, acceleration, async_mode)

    grab_from_back(joint_mode, speed, acceleration, async_mode)
    rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)


def pos_joint_deg2rad(pos):
    return [np.deg2rad(joint) for joint in pos]


# POS_CAM_JOINT = [-0.042, -2.072, -0.5866, -2.072, 3.195, 2.5454]
# POS_UP_JOINT = [-0.5962, -2.0715, -0.5866, -2.0542, 1.5708, 2.5454]
# POS_UP1_JOINT = [-0.5962, -1.9636, -1.2613, -1.4874, 1.5708, 2.5454]


POS_UP_JOINT = pos_joint_deg2rad([-28.61, -115.85, -47.42, -106.56, 90, 154.23])
POS_UP1_JOINT = pos_joint_deg2rad([-28.66, -113.51, -67.1, -89.22, 90.1, 154.23])
POS_CAM_JOINT = pos_joint_deg2rad([-2.41, -118.72, -33.62, -118.72, 183.06, 0])


def move_to_camera(camera_callback, wall_deg_list, cam_roi, cube_edge, cube_ang, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    sleep_time = 10
    open_gripper()

    # Ścianka U
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)
    success = camera_callback(0, wall_deg_list, cam_roi, cube_edge, cube_ang)
    print("Zeskanowano ściankę U")
    if not success:
        print("Błąd skanowania")
        return False

    print("Kolory ścianki U:")
    print(glob_tiles_list[0])
    print("")
    time.sleep(sleep_time)

    # Ścianka F
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_DOWN_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UP4_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)
    success = camera_callback(1, wall_deg_list, cam_roi, cube_edge, cube_ang)
    print("Zeskanowano ściankę F")
    if not success:
        print("Błąd skanowania")
        return False

    print("Kolory ścianki F:")
    print(glob_tiles_list[1])
    print("")
    time.sleep(sleep_time)

     # Ścianka R
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1R_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)
    success = camera_callback(2, wall_deg_list, cam_roi, cube_edge, cube_ang)
    print("Zeskanowano ściankę R")
    if not success:
        print("Błąd skanowania")
        return False

    print("Kolory ścianki R:")
    print(glob_tiles_list[2])
    print("")
    time.sleep(sleep_time)

     # Ścianka B
    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1R_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UPB_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1B_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UPB_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)
    success = camera_callback(3, wall_deg_list, cam_roi, cube_edge, cube_ang)
    print("Zeskanowano ściankę B")
    if not success:
        print("Błąd skanowania")
        return False

    print("Kolory ścianki B:")
    print(glob_tiles_list[0])
    print("")
    time.sleep(sleep_time)

    # Ścianka L
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1R_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)
    success = camera_callback(4, wall_deg_list, cam_roi, cube_edge, cube_ang)
    print("Zeskanowano ściankę L")
    if not success:
        print("Błąd skanowania")
        return False

    print("Kolory ścianki L:")
    print(glob_tiles_list[4])
    print("")
    time.sleep(sleep_time)

    # Ścianka D
    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1R_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_DOWN_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UP4_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)
    success = camera_callback(5, wall_deg_list, cam_roi, cube_edge, cube_ang)
    print("Zeskanowano ściankę D")
    if not success:
        print("Błąd skanowania")
        return False

    print("Kolory ścianki D:")
    print(glob_tiles_list[5])
    print("")
    time.sleep(sleep_time)

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
    open_gripper()
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)

    return True


def prepare_before_start_moves(camera_callback, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)

    roi, edge, ang = camera_callback()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
    open_gripper()

    time.sleep(0)

    return roi, edge, ang
