import time

import numpy as np

from rtde_config import rtde_c, rtde_r, rtde_i_o

from rubik_vision_2 import glob_tiles_list


VELOCITY = 1
ACCELERATION = 0.5


def pos_joint_deg2rad(pos):
    return [np.deg2rad(joint) for joint in pos]


POS_HOME = [-1.5708, -1.7453, -1.0472, -1.9199, 1.5708, 0]
POS_START_JOINT = pos_joint_deg2rad([0, -107.15, 50.47, -117.21, 90, 180])

POS_CAM_JOINT = pos_joint_deg2rad([-2.41, -118.72, -33.62, -118.72, 183.06, 0])
POS_CAM2_JOINT = pos_joint_deg2rad([-2.41, -118.72, -33.62, -118.72, 183.06, 180])

POS_ABOVE_HOLE_JOINT = [-0.4281, -2.511, -0.1386, -2.0548, 1.5782, 2.7179]

POS_HOLE = [0.3834, -0.2959, 0.1066, 2.2244, 2.2148, 0.0211]

POS_ABOVE_HOLE = [0.3834, -0.2959, 0.154, 2.2244, 2.2148, 0.0211]
POS_ABOVE_HOLE1 = [0.3834, -0.2959, 0.154, -3.1338, 0.0067, -0.0174]
POS_ABOVE_HOLE2 = [0.3834, -0.2959, 0.154, -2.2074, 2.2166, -0.0036]
POS_ABOVE_HOLE3 = [0.3834, -0.2959, 0.154, 0.0066, 3.1304, 0.012]

POS_ROTATE = [0.3834, -0.2959, 0.1187, 2.2244, 2.2148, 0.0211]

POS_DOWN_END_JOINT = [-0.5022, -2.072, -0.9866, -1.6468, 1.5832, 2.6463]

POS_UP_JOINT = [-0.5018, -2.0982, -0.7998, -1.8073, 1.5822, 2.6462]
POS_DOWN_JOINT = [-0.5025, -2.0685, -1.073, -1.5639, 1.5837, 2.6463]

POS_UPR_JOINT = [-0.5018, -2.0982, -0.7998, -1.8073, 1.5822, 2.6462 + 1.5708]
POS_DOWNR_JOINT = [-0.5025, -2.0685, -1.073, -1.5639, 1.5837, 2.6463 + 1.5708]

POS_UPL_JOINT = [-0.5018, -2.0982, -0.7998, -1.8073, 1.5822, 2.6462 - 1.5708]
POS_DOWNL_JOINT = [-0.5025, -2.0685, -1.073, -1.5639, 1.5837, 2.6463 - 1.5708]

POS_UPB_JOINT = [-0.5018, -2.0982, -0.7998, -1.8073, 1.5822, 2.6462 + 3.1416]
POS_DOWNB_JOINT = [-0.5025, -2.0685, -1.073, -1.5639, 1.5837, 2.6463 + 3.1416]

POS_BACK_JOINT = [-3.6591, -0.9355, 1.7291, -0.8088, 2.6443, 1.5787]
POS_BACK_DOWN_BEHIND_JOINT = [-3.3251, -0.9365, 1.7314, -0.8424, 2.978, 1.5465]
POS_BACK_UP_BEHIND_JOINT = [-3.3243, -1.127, 1.5909, -0.4938, 2.9797, 1.5641]
POS_UP_BACK_JOINT = [-3.6473, -1.1193, 1.5699, -0.4606, 2.6569, 1.5847]


# FUNKCJA umożliwiająca otwarcie chwytaka
def open_gripper():
    rtde_i_o.setStandardDigitalOut(5, True)


# FUNKCJA umożliwiająca zamknięcie chwytaka
def close_gripper():
    rtde_i_o.setStandardDigitalOut(5, False)


# FUNKCJA umożliwiająca dojazd do pozycji domowej
def go_home(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_HOME, speed, acceleration)


# FUNKCJA umożliwiająca dojazd do pozycji startowej (dla rozwiązywania kostki Rubika)
def go_start_pose(speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    rtde_c.moveJ(POS_START_JOINT, speed, acceleration, async_mode)


def start_move(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    if joint_mode:
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_DOWN_JOINT, speed, acceleration, async_mode)
        close_gripper()
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)


def grab_from_back(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    if joint_mode:
        rtde_c.moveJ(POS_BACK_UP_BEHIND_JOINT, speed, acceleration), async_mode
        rtde_c.moveJ(POS_BACK_DOWN_BEHIND_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_BACK_JOINT, speed, acceleration, async_mode)
        close_gripper()

        rtde_c.moveJ(POS_UP_BACK_JOINT, speed, acceleration, async_mode)
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)


def rotate_wall_to_back(wall, joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    if wall not in ['F', 'R', 'L', 'D']:
        raise ValueError('Niepoprawny symbol literowy ruchu')

    angle_rotate_dict = {'F': (-np.pi), 'R': (np.pi/2), 'L': (-np.pi/2), 'D': 0}

    if joint_mode:
        pos_up_joint_dict = {'F': POS_UPB_JOINT, 'R': POS_UPL_JOINT, 'L': POS_UPR_JOINT, 'D': POS_UPB_JOINT}
        pos_down_joint_dict = {'F': POS_DOWNB_JOINT, 'R': POS_DOWNL_JOINT, 'L': POS_DOWNR_JOINT, 'D': POS_DOWNB_JOINT}

        rtde_c.moveJ(pos_up_joint_dict[wall], speed, acceleration, async_mode)
        rtde_c.moveJ(pos_down_joint_dict[wall], speed, acceleration, async_mode)

        open_gripper()
        rtde_c.moveJ(pos_up_joint_dict[wall], speed, acceleration, async_mode)

        curr_joints = rtde_r.getActualQ()
        curr_joints[5] = curr_joints[5] + angle_rotate_dict[wall]
        rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)


def rotate_and_come_back(joint_mode=True, speed=VELOCITY, acceleration=ACCELERATION, reverse=False, double=False, async_mode=False):
    if joint_mode:
        rtde_c.moveJ(POS_ABOVE_HOLE_JOINT, speed, acceleration, async_mode)
        rtde_c.moveL(POS_HOLE, speed/10, acceleration/5, async_mode)
        open_gripper()

        rtde_c.moveL(POS_ROTATE, speed/10, acceleration/5, async_mode)
        close_gripper()

        curr_joints = rtde_r.getActualQ()
        if reverse:
            curr_joints[5] -= np.pi / 2
            next_pos = POS_ABOVE_HOLE3
        elif double:
            curr_joints[5] += np.pi
            next_pos = POS_ABOVE_HOLE2
        else:
            curr_joints[5] += np.pi / 2
            next_pos = POS_ABOVE_HOLE1

        rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)
        open_gripper()

        rtde_c.moveL(next_pos, speed/10, acceleration/5, async_mode)

        curr_joints = rtde_r.getActualQ()
        if reverse:
            curr_joints[5] += np.pi / 2
        elif double:
            curr_joints[5] -= np.pi
        else:
            curr_joints[5] -= np.pi / 2
        rtde_c.moveJ(curr_joints, speed, acceleration, async_mode)
        rtde_c.moveL(POS_HOLE, speed/10, acceleration/5, async_mode)
        close_gripper()

        rtde_c.moveL(POS_ABOVE_HOLE, speed/10, acceleration/5, async_mode)
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)

        rtde_c.moveJ(POS_DOWN_END_JOINT, speed, acceleration, async_mode)
        open_gripper()
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)


def leave_cube_earlier(joint_mode=True, speed=VELOCITY, accel=ACCELERATION, async_mode=False):
    if joint_mode:
        rtde_c.moveJ(POS_DOWN_JOINT, speed, accel, async_mode)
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
    if joint_mode:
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
    if joint_mode:
        rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
        grab_from_back(joint_mode, speed, acceleration, async_mode)
        rotate_wall_to_back('D', joint_mode, speed, acceleration, async_mode)

    grab_from_back(joint_mode, speed, acceleration, async_mode)
    if rotate:
        rotate_and_come_back(joint_mode, speed, acceleration, reverse, double, async_mode)
    else:
        leave_cube_earlier(joint_mode, speed, acceleration, async_mode)


def move_to_camera(camera_callback, wall_deg_list, cam_roi, cube_edge, cube_ang, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    sleep_time = 1
    open_gripper()

    # Ścianka U
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_DOWN_JOINT, speed, acceleration, async_mode)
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
    rtde_c.moveJ(POS_DOWN_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_UP_BEHIND_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_DOWN_BEHIND_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UP_BACK_JOINT, speed, acceleration, async_mode)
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
    rtde_c.moveJ(POS_DOWN_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_DOWNR_JOINT, speed, acceleration, async_mode)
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
    rtde_c.moveJ(POS_DOWNR_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UPB_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_DOWNB_JOINT, speed, acceleration, async_mode)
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
    rtde_c.moveJ(POS_DOWN_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_DOWNR_JOINT, speed, acceleration, async_mode)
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
    rtde_c.moveJ(POS_DOWNR_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UPR_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_UP_BEHIND_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_DOWN_BEHIND_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_BACK_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UP_BACK_JOINT, speed, acceleration, async_mode)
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
    rtde_c.moveJ(POS_DOWN_JOINT, speed, acceleration, async_mode)
    open_gripper()
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)

    return True


def prepare_before_start_moves(camera_callback, speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_DOWN_JOINT, speed, acceleration, async_mode)
    close_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_CAM_JOINT, speed, acceleration, async_mode)

    roi, edge, ang = camera_callback()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_ABOVE_HOLE_JOINT, speed, acceleration, async_mode)
    rtde_c.moveL(POS_HOLE, speed, acceleration, async_mode)

    rtde_c.moveJ(POS_DOWN_JOINT, speed, acceleration, async_mode)
    open_gripper()

    return roi, edge, ang


def place_cube_properly(speed=VELOCITY, acceleration=ACCELERATION, async_mode=False):
    open_gripper()
    rtde_c.moveJ(POS_ABOVE_HOLE_JOINT, speed, acceleration, async_mode)

    rtde_c.moveL(POS_HOLE, speed/10, acceleration/5, async_mode)
    close_gripper()

    rtde_c.moveL(POS_ABOVE_HOLE, speed/10, acceleration/5, async_mode)
    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
    rtde_c.moveJ(POS_DOWN_END_JOINT, speed, acceleration, async_mode)
    open_gripper()

    rtde_c.moveJ(POS_UP_JOINT, speed, acceleration, async_mode)
