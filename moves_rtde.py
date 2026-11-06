import time

import numpy as np

from rtde_config import rtde_c, rtde_r, rtde_i_o

from rubik_vision_2 import glob_tiles_list


def pos_joint_deg2rad(pos):
    return [np.deg2rad(joint) for joint in pos]


POS_HOME = [-1.5708, -1.7453, -1.0472, -1.9199, 1.5708, 0]
POS_START = pos_joint_deg2rad([0, -107.15, 50.47, -117.21, 90, 180])

POS_UP_JOINT = pos_joint_deg2rad([-28.61, -115.85, -47.42, -106.56, 90, 154.23])
POS_UP1_JOINT = pos_joint_deg2rad([-28.66, -113.51, -67.1, -89.22, 90.1, 154.23])

POS_CAM_JOINT = pos_joint_deg2rad([-2.41, -118.72, -33.62, -118.72, 183.06, 0])
POS_CAM2_JOINT = pos_joint_deg2rad([-2.41, -118.72, -33.62, -118.72, 183.06, 180])

POS_BACK_JOINT = pos_joint_deg2rad([-209.2, -58.16, 104.63, -47.33, 151.98, 90.48])
POS_BACK_DOWN_JOINT = pos_joint_deg2rad([-194.43, -57.75, 103.88, -47.97, 166.74, 89.49])
POS_BACK_UP_JOINT = pos_joint_deg2rad([-194.38, -69.5, 94.18, -25.7, 166.84, 90.31])
POS_UP4_JOINT = pos_joint_deg2rad([-208.73, -70.14, 94.1, -24.44, 152.49, 90.87])

POS_UPR_JOINT = pos_joint_deg2rad([-28.61, -115.85, -47.42, -106.56, 90, 244.23])
POS_UP1R_JOINT = pos_joint_deg2rad([-28.66, -113.51, -67.1, -89.22, 90.1, 244.23])

POS_UPL_JOINT = pos_joint_deg2rad([-28.61, -115.85, -47.42, -106.56, 90, 64.23])
POS_UP1L_JOINT = pos_joint_deg2rad([-28.66, -113.51, -67.1, -89.22, 90.1, 64.23])

POS_UPB_JOINT = pos_joint_deg2rad([-28.61, -115.85, -47.42, -106.56, 90, 334.23])
POS_UP1B_JOINT = pos_joint_deg2rad([-28.66, -113.51, -67.1, -89.22, 90.1, 334.23])

POS_ABOVE_JOINT = pos_joint_deg2rad([-22.62, -141.56, -1.01, -127.25, 89.73, 159.57])
POS_ABOVE1_JOINT = pos_joint_deg2rad([-22.62, -141.56, -1.01, -127.25, 89.73, 249.57])
POS_ABOVE2_JOINT = pos_joint_deg2rad([-22.62, -141.56, -1.01, -127.25, 89.73, 339.57])
POS_ABOVE3_JOINT = pos_joint_deg2rad([-22.62, -141.56, -1.01, -127.25, 89.73, 69.57])

POS_IN_JOINT = pos_joint_deg2rad([-22.54, -130.25, -39.77, -99.81, 90, 159.74])
POS_ROTATE_JOINT = pos_joint_deg2rad([-22.5, -133.11, -27.33, -109.39, 89.93, 159.74])

VELOCITY = 1
ACCELERATION = 0.5


# FUNKCJA umożliwiająca otwarcie chwytaka
def open_gripper():
    rtde_i_o.setStandardDigitalOut(5, True)


def close_gripper():
    rtde_i_o.setStandardDigitalOut(5, False)


def go_home(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_HOME, speed, acceleration)


def go_start_pose(speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    rtde_c.moveJ(POS_START, speed, acceleration, async_mode)


def start_move(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    if not joint_mode:
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)
        rtde_c.moveL(POS_UP1, speed, acceleration, async_mode)
        close_gripper()
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)

    else:
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
        close_gripper()
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)


def grab_from_back(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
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


def rotate_wall_to_back(wall, joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    if wall not in ['F', 'R', 'L']:
        raise ValueError('Niepoprawny symbol literowy ruchu')

    angle_rotate_dict = {'F': (-np.pi), 'R': (np.pi/2), 'L': (-np.pi/2)}

    if not joint_mode:
        pos_up_dict = {'F': POS_UPB, 'R': POS_UPL, 'L': POS_UPR}
        pos_down_dict = {'F': POS_UP1B, 'R': POS_UP1L, 'L': POS_UP1R}

        rtde_c.moveL(pos_up_dict[wall], speed, acceleration, async_mode)
        rtde_c.moveL(pos_down_dict[wall], speed, acceleration, async_mode)

        open_gripper()
        rtde_c.moveL(pos_up_dict[wall], speed, acceleration, async_mode)

    else:
        pos_up_joint_dict = {'F': POS_UPB_JOINT, 'R': POS_UPL_JOINT, 'L': POS_UPR_JOINT}
        pos_down_joint_dict = {'F': POS_UP1B_JOINT, 'R': POS_UP1L_JOINT, 'L': POS_UP1R_JOINT}

        rtde_c.moveJ(pos_up_joint_dict[wall], speed, acceleration, async_mode)
        rtde_c.moveJ(pos_down_joint_dict[wall], speed, acceleration, async_mode)

        open_gripper()
        rtde_c.moveJ(pos_up_joint_dict[wall], speed, acceleration, async_mode)

    curr_joints = rtde_r.getActualQ()
    curr_joints[5] = curr_joints[5] + angle_rotate_dict[wall]
    rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)


def rotate_and_come_back(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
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
        rtde_c.moveJ(POS_ABOVE_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_IN_JOINT, speed, acceleration, async_mode)
        open_gripper()

        rtde_c.moveJ(POS_ROTATE_JOINT, speed, acceleration, async_mode)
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

        rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)
        open_gripper()

        rtde_c.moveJ(next_pos, speed, acceleration, async_mode)

        curr_joints = rtde_r.getActualQ()
        if reverse:
            curr_joints[5] += np.pi / 2
        elif double:
            curr_joints[5] -= np.pi
        else:
            curr_joints[5] -= np.pi / 2
        rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_IN_JOINT, speed, acceleration, async_mode)
        close_gripper()

        rtde_c.moveJ(POS_ABOVE_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)

        rtde_c.moveJ(POS_UP1_JOINT, speed, acceleration, async_mode)
        open_gripper()
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)


def leave_cube_earlier(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    if not joint_mode:
        rtde_c.moveL(POS_UP1, speed, accel, async_mode)
        open_gripper()

        rtde_c.moveL(POS_UP, speed, accel, async_mode)
    else:
        rtde_c.moveJ(POS_UP1_JOINT, speed, accel, async_mode)
        open_gripper()

        rtde_c.moveJ(POS_UP_JOINT, speed, accel, async_mode)


def rotate_green_wall_to_front(mv_blue, joint_mode, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    if mv_blue in ['R', 'F', 'L']:
        start_move(joint_mode, speed, acceleration, async_mode)
        rotate_wall_to_back(mv_blue, joint_mode, speed, acceleration, async_mode)


def U(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_U(joint_mode, speed, accel, async_mode=async_mode)


def U_prim(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_U(joint_mode, speed, accel, reverse=True, async_mode=async_mode)


def U2(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    move_U(joint_mode, speed, accel, double=True, async_mode=async_mode)


def move_U(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    start_move(joint_mode, speed, acceleration, async_mode)
    rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)


def F(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_F(joint_mode, speed, accel, async_mode=async_mode, rotate=rotate)


def F_prim(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_F(joint_mode, speed, accel, reverse=True, async_mode=async_mode, rotate=rotate)


def F2(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_F(joint_mode, speed, accel, double=True, async_mode=async_mode, rotate=rotate)


def move_F(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False, rotate=True):
    start_move(joint_mode, speed, acceleration, async_mode)
    rotate_wall_to_back('F', joint_mode, speed, acceleration, async_mode)
    grab_from_back(joint_mode, speed, acceleration, async_mode)
    if rotate:
        rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)
    else:
        leave_cube_earlier(joint_mode, speed, acceleration, async_mode)


def R(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_R(joint_mode, speed, accel, async_mode=async_mode, rotate=rotate)


def R_prim(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_R(joint_mode, speed, accel, reverse=True, async_mode=async_mode, rotate=rotate)


def R2(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_R(joint_mode, speed, accel, double=True, async_mode=async_mode, rotate=rotate)


def move_R(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False, rotate=True):
    start_move(joint_mode, speed, acceleration, async_mode)
    rotate_wall_to_back('R', joint_mode, speed, acceleration, async_mode)
    grab_from_back(joint_mode, speed, acceleration, async_mode)
    if rotate:
        rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)
    else:
        leave_cube_earlier(joint_mode, speed, acceleration, async_mode)

def B(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_B(joint_mode, speed, accel, async_mode=async_mode, rotate=rotate)


def B_prim(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_B(joint_mode, speed, accel, reverse=True, async_mode=async_mode, rotate=rotate)


def B2(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_B(joint_mode, speed, accel, double=True, async_mode=async_mode, rotate=rotate)


def move_B(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False, rotate=True):
    if not joint_mode:
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)
    else:
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    grab_from_back(joint_mode, speed, acceleration, async_mode)
    if rotate:
        rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)
    else:
        leave_cube_earlier(joint_mode, speed, acceleration, async_mode)


def L(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_L(joint_mode, speed, accel, async_mode=async_mode, rotate=rotate)


def L_prim(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_L(joint_mode, speed, accel, reverse=True, async_mode=async_mode, rotate=rotate)


def L2(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_L(joint_mode, speed, accel, double=True, async_mode=async_mode, rotate=rotate)


def move_L(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False, rotate=True):
    start_move(joint_mode, speed, acceleration, async_mode)
    rotate_wall_to_back('L', joint_mode, speed, acceleration, async_mode)
    grab_from_back(joint_mode, speed, acceleration, async_mode)
    if rotate:
        rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)
    else:
        leave_cube_earlier(joint_mode, speed, acceleration, async_mode)


def D(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_D(joint_mode, speed, accel, async_mode=async_mode, rotate=rotate)


def D_prim(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_D(joint_mode, speed, accel, reverse=True, async_mode=async_mode, rotate=rotate)


def D2(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False, rotate=True):
    move_D(joint_mode, speed, accel, double=True, async_mode=async_mode, rotate=rotate)


def move_D(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False, rotate=True):
    if not joint_mode:
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)
        grab_from_back(joint_mode, speed, acceleration, async_mode)
        rtde_c.moveL(POS_UP1, speed, acceleration, async_mode)
        open_gripper()
        rtde_c.moveL(POS_UP, speed, acceleration, async_mode)

    else:
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
        grab_from_back(joint_mode, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_UPB_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_UP1B_JOINT, speed, acceleration, async_mode)
        open_gripper()
        rtde_c.moveJ(POS_UPB_JOINT, speed, acceleration, async_mode)

    grab_from_back(joint_mode, speed, acceleration, async_mode)
    if rotate:
        rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)
    else:
        leave_cube_earlier(joint_mode, speed, acceleration, async_mode)


# POS_CAM_JOINT = [-0.042, -2.072, -0.5866, -2.072, 3.195, 2.5454]
# POS_UP_JOINT = [-0.5962, -2.0715, -0.5866, -2.0542, 1.5708, 2.5454]
# POS_UP1_JOINT = [-0.5962, -1.9636, -1.2613, -1.4874, 1.5708, 2.5454]


def move_to_camera(camera_callback, wall_deg_list, cam_roi, cube_edge, cube_ang, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    sleep_time = 1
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
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)
    success = camera_callback(3, wall_deg_list, cam_roi, cube_edge, cube_ang)
    print("Zeskanowano ściankę B")
    if not success:
        print("Błąd skanowania")
        return False

    print("Kolory ścianki B:")
    print(glob_tiles_list[3])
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
    rtde_c.moveJ(POS_CAM2_JOINT, speed, acceleration, async_mode)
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

    return roi, edge, ang
