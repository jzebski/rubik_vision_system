import rtde_control
import rtde_receive
import rtde_io

# ROBOT_IP = "172.17.0.2"
ROBOT_IP = "192.168.0.10"

rtde_i_o = rtde_io.RTDEIOInterface(ROBOT_IP)
rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
