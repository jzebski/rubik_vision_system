import rtde_control
import rtde_receive
import rtde_io

# ROBOT_IP = "172.17.0.2"   # adres IP robota UR3 (w symulacji Webots)
ROBOT_IP = "192.168.0.10"   # Adres IP robota UR3

rtde_i_o = rtde_io.RTDEIOInterface(ROBOT_IP)            # Interfejs do sterowania wyjściami cyfrowymi robota UR3
rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)    # Interferjs do sterowania robotem (rtde_control)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)    # Interfejs do przechwytywania informacji o aktualnym położeniu robota (rtde_receive)
