ROBOT_IP = "192.168.1.100"

POS_HOME = [0.2, -0.4, 0.4, 3.14, 0.0, 0.0]
POS_ABOVE_CUBE = [0.3, -0.3, 0.2, 3.14, 0.0, 0.0]

POS_GRIP_TOP = [0.3, -0.3, 0.1, 3.14, 0.0, 0.0]
POS_GRAB_TOP_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_FRONT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_RIGHT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_LEFT_IN = [0, 0, 0, 0, 0, 0]
POS_GRAB_BACK_IN = [0, 0, 0, 0, 0, 0]

VELOCITY = 0.5
ACCELERATION = 0.3


def close_gripper(*args):
    pass


def open_gripper(*args):
    pass


def U(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_ABOVE_CUBE)
    rtde_c.moveL(POS_GRIP_TOP)
    close_gripper()

    curr_joints = rtde_c.getActualQ()
    curr_joints[5] += 1.5708    # +90 stopni w radianach
    rtde_c.moveJ(curr_joints, speed, acceleration)

    open_gripper()
    rtde_c.moveL(POS_ABOVE_CUBE)


def U_prim(speed=VELOCITY, acceleration=ACCELERATION):
    rtde_c.moveJ(POS_ABOVE_CUBE)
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
