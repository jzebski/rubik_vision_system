import rtde_control
import rtde_receive
import socket

from main import open_gripper_rdk, close_gripper_rdk

ROBOT_IP = "172.17.0.2"

# HOME_XYZ = [131, 328, 192.5]
# CUBE_XYZ = [131, 328, 58]
# TURN_XYZ = [-131, 328, 88]
POS_HOME = [1.5708, -1.7453, -1.0472, -1.9199, 1.5708, 0]

POS_GRIP_TOP = [0.3, -0.3, 0.1, 3.14, 0.0, 0.0]

POS_CUBE = [0.131, 0.328, 0.068]
POS_GRAB_TOP_BEFORE = [-0.131, 0.328, 0.1925, 2.2214, -2.2214, 0]
POS_GRAB_TOP = [-0.131, 0.328, 0.088, 2.2214, -2.2214, 0]
POS_GRAB_FRONT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_RIGHT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_LEFT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_BACK_IN = [0, 0, 0, 0, 0, 0]

VELOCITY = 0.5
ACCELERATION = 0.3

rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)


def open_gripper(rdk):

    open_gripper_rdk(rdk)


def close_gripper(rdk):
    close_gripper_rdk(rdk)


def go_home(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_HOME, speed, acceleration)


def U(cube_away, speed=VELOCITY, acceleration=ACCELERATION):
    # rtde_c.moveJ(POS_ABOVE_CUBE)
    # rtde_c.moveL(POS_GRIP_TOP)
    # close_gripper()

    if cube_away:
        rtde_c.moveL(POS_GRAB_TOP_BEFORE, speed, acceleration)
        rtde_c.moveL(POS_GRAB_TOP, speed, acceleration)
    else:
        rtde_c.moveJ(POS_HOME, speed, acceleration)
        rtde_c.moveL(POS_CUBE, speed, acceleration)

    curr_joints = rtde_r.getActualQ()

    curr_joints[5] += 1.5708
    rtde_c.moveJ(curr_joints, speed, acceleration)
    # tcp_pose = rtde_r.getActualTCPPose()
    # print("tcp_pose: ", tcp_pose)
    #
    # open_gripper()
    # rtde_c.moveL(POS_ABOVE_CUBE)


def U_prim(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_HOME)
    rtde_c.moveL(POS_GRIP_TOP)
    close_gripper()

    curr_joints = rtde_c.getActualQ()
    curr_joints[5] -= 1.5708  # -90 stopni w radianach
    rtde_c.moveJ(curr_joints, speed, acceleration)

    open_gripper()
    rtde_c.moveL(POS_ABOVE_CUBE)


def U2(speed=VELOCITY, acceleration=ACCELERATION):
    U(speed, acceleration)
    U(speed, acceleration)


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
