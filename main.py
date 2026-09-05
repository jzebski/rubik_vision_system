import cv2
import numpy as np

from rubik_screen import RubikScreen
from rubik_tile import RubikTile
from rubik_cube import RubikCube
from tile_color import TileColor
from wall_name import WallName
from copy import deepcopy
import moves_rtde
import math
import threading
import kociemba
import time

from rubik_vision import detect_wall, rotate_wall


def moves_sequence(cube, screen, moves_str, disp_time):
    screen.draw_cube(cube)
    screen.show()
    cv2.waitKey(disp_time)
    moves_list = moves_str.split(" ")
    move_num = 0
    for move in moves_list:
        screen.disp_moves_list(moves_str, move_num)
        cube.move(move)
        screen.draw_cube(cube)
        screen.show()
        cv2.waitKey(disp_time)
        move_num += 1
    cv2.destroyAllWindows()


def rotate_to_white_top(tiles_list, mid_colors):
    new_tiles_list = tiles_list.copy()
    white_loc = np.argwhere(mid_colors == TileColor.WHITE)[0][0]
    new_mid_colors = mid_colors.copy()
    if white_loc != 0:
        if white_loc == 1:
            new_tiles_list[3] = rotate_wall(tiles_list[0], 2)
            new_tiles_list[0] = rotate_wall(tiles_list[1], 0)
            new_tiles_list[2] = rotate_wall(tiles_list[2], 3)
            new_tiles_list[5] = rotate_wall(tiles_list[3], 2)
            new_tiles_list[4] = rotate_wall(tiles_list[4], 1)
            new_tiles_list[1] = rotate_wall(tiles_list[5], 0)
            new_mid_colors[3] = mid_colors[0]
            new_mid_colors[0] = mid_colors[1]
            new_mid_colors[5] = mid_colors[3]
            new_mid_colors[1] = mid_colors[5]
        elif white_loc == 2:
            new_tiles_list[4] = rotate_wall(tiles_list[0], 1)
            new_tiles_list[1] = rotate_wall(tiles_list[1], 1)
            new_tiles_list[0] = rotate_wall(tiles_list[2], 1)
            new_tiles_list[3] = rotate_wall(tiles_list[3], 3)
            new_tiles_list[5] = rotate_wall(tiles_list[4], 1)
            new_tiles_list[2] = rotate_wall(tiles_list[5], 1)
            new_mid_colors[4] = mid_colors[0]
            new_mid_colors[0] = mid_colors[2]
            new_mid_colors[5] = mid_colors[4]
            new_mid_colors[2] = mid_colors[5]
        elif white_loc == 3:
            new_tiles_list[1] = rotate_wall(tiles_list[0], 0)
            new_tiles_list[5] = rotate_wall(tiles_list[1], 0)
            new_tiles_list[2] = rotate_wall(tiles_list[2], 1)
            new_tiles_list[0] = rotate_wall(tiles_list[3], 2)
            new_tiles_list[4] = rotate_wall(tiles_list[4], 3)
            new_tiles_list[3] = rotate_wall(tiles_list[5], 2)
            new_mid_colors[1] = mid_colors[0]
            new_mid_colors[5] = mid_colors[1]
            new_mid_colors[0] = mid_colors[3]
            new_mid_colors[3] = mid_colors[5]
        elif white_loc == 4:
            new_tiles_list[2] = rotate_wall(tiles_list[0], 1)
            new_tiles_list[1] = rotate_wall(tiles_list[1], 3)
            new_tiles_list[5] = rotate_wall(tiles_list[2], 1)
            new_tiles_list[3] = rotate_wall(tiles_list[3], 1)
            new_tiles_list[0] = rotate_wall(tiles_list[4], 1)
            new_tiles_list[4] = rotate_wall(tiles_list[5], 1)
            new_mid_colors[2] = mid_colors[0]
            new_mid_colors[5] = mid_colors[2]
            new_mid_colors[0] = mid_colors[4]
            new_mid_colors[4] = mid_colors[5]
        elif white_loc == 5:
            new_tiles_list[5] = rotate_wall(tiles_list[0], 0)
            new_tiles_list[3] = rotate_wall(tiles_list[1], 2)
            new_tiles_list[2] = rotate_wall(tiles_list[2], 2)
            new_tiles_list[1] = rotate_wall(tiles_list[3], 2)
            new_tiles_list[4] = rotate_wall(tiles_list[4], 2)
            new_tiles_list[0] = rotate_wall(tiles_list[5], 0)
            new_mid_colors[5] = mid_colors[0]
            new_mid_colors[3] = mid_colors[1]
            new_mid_colors[1] = mid_colors[3]
            new_mid_colors[0] = mid_colors[5]
    green_loc = np.argwhere(new_mid_colors == TileColor.GREEN)[0][0]
    ret_tiles_list = new_tiles_list.copy()
    if green_loc != 1:
        if green_loc == 2:
            ret_tiles_list[0] = rotate_wall(new_tiles_list[0], 3)
            ret_tiles_list[4] = rotate_wall(new_tiles_list[1], 0)
            ret_tiles_list[1] = rotate_wall(new_tiles_list[2], 0)
            ret_tiles_list[2] = rotate_wall(new_tiles_list[3], 0)
            ret_tiles_list[3] = rotate_wall(new_tiles_list[4], 0)
            ret_tiles_list[5] = rotate_wall(new_tiles_list[5], 1)
        elif green_loc == 3:
            ret_tiles_list[0] = rotate_wall(new_tiles_list[0], 2)
            ret_tiles_list[3] = rotate_wall(new_tiles_list[1], 0)
            ret_tiles_list[4] = rotate_wall(new_tiles_list[2], 0)
            ret_tiles_list[1] = rotate_wall(new_tiles_list[3], 0)
            ret_tiles_list[2] = rotate_wall(new_tiles_list[4], 0)
            ret_tiles_list[5] = rotate_wall(new_tiles_list[5], 2)
        elif green_loc == 4:
            ret_tiles_list[0] = rotate_wall(new_tiles_list[0], 1)
            ret_tiles_list[2] = rotate_wall(new_tiles_list[1], 0)
            ret_tiles_list[3] = rotate_wall(new_tiles_list[2], 0)
            ret_tiles_list[4] = rotate_wall(new_tiles_list[3], 0)
            ret_tiles_list[1] = rotate_wall(new_tiles_list[4], 0)
            ret_tiles_list[5] = rotate_wall(new_tiles_list[5], 3)
    else:
        ret_tiles_list = new_tiles_list.copy()
    return ret_tiles_list


def convert_to_kociemba(cube):
    # U - biały
    # F - zielony
    # R - czerwony
    # B - niebieski
    # L - pomarańczowy
    # D - żółty
    cube_str = ""
    tiles_conv = deepcopy(cube.tiles_list)
    tiles_conv = [tiles_conv[0], tiles_conv[2], tiles_conv[1], tiles_conv[5], tiles_conv[4], tiles_conv[3]]
    for wall in tiles_conv:
        for tile in wall:
            if tile.color == TileColor.WHITE:
                cube_str += 'U'
            elif tile.color == TileColor.GREEN:
                cube_str += 'F'
            elif tile.color == TileColor.RED:
                cube_str += 'R'
            elif tile.color == TileColor.BLUE:
                cube_str += 'B'
            elif tile.color == TileColor.ORANGE:
                cube_str += 'L'
            elif tile.color == TileColor.YELLOW:
                cube_str += 'D'
            else:
                print("Niepoprawny kolor kafelka")
                return
    return cube_str


def convert_from_kociemba(cube_koc):
    # U - biały
    # F - zielony
    # R - czerwony
    # B - niebieski
    # L - pomarańczowy
    # D - żółty
    cube_koc = [cube_koc[:9], cube_koc[18:27], cube_koc[9:18], cube_koc[45:], cube_koc[36:45], cube_koc[27:36]]
    cube_tiles = [[] for _ in range(6)]
    i = 0
    walls = [WallName.UP, WallName.FRONT, WallName.RIGHT, WallName.BACK, WallName.LEFT, WallName.DOWN]
    for wall in cube_koc:
        j = 0
        for tile_str in wall:
            if tile_str == 'U':
                cube_tiles[i].append(RubikTile(TileColor.WHITE, walls[i], j))
            elif tile_str == 'F':
                cube_tiles[i].append(RubikTile(TileColor.GREEN, walls[i], j))
            elif tile_str == 'R':
                cube_tiles[i].append(RubikTile(TileColor.RED, walls[i], j))
            elif tile_str == 'B':
                cube_tiles[i].append(RubikTile(TileColor.BLUE, walls[i], j))
            elif tile_str == 'L':
                cube_tiles[i].append(RubikTile(TileColor.ORANGE, walls[i], j))
            elif tile_str == 'D':
                cube_tiles[i].append(RubikTile(TileColor.YELLOW, walls[i], j))
            else:
                print("Niepoprawny znacznik koloru")
                return
            j += 1
        i += 1
    cube_tiles = np.array(cube_tiles)
    return RubikCube(cube_tiles)


def robot_move(move_str, supervisor, motors, cube):
    if move_str == "U":
        moves_rtde.U(supervisor, motors, cube)
    elif move_str == "U'":
        moves_rtde.U_prim()
    elif move_str == "U2":
        moves_rtde.U2()
    elif move_str == "F":
        moves_rtde.F()
    elif move_str == "F'":
        moves_rtde.F_prim()
    elif move_str == "F2":
        moves_rtde.F2()
    elif move_str == "R":
        moves_rtde.R()
    elif move_str == "R'":
        moves_rtde.R_prim()
    elif move_str == "R2":
        moves_rtde.R2()
    elif move_str == "B":
        moves_rtde.B()
    elif move_str == "B'":
        moves_rtde.B_prim()
    elif move_str == "B2":
        moves_rtde.B2()
    elif move_str == "L":
        moves_rtde.L()
    elif move_str == "L'":
        moves_rtde.L_prim()
    elif move_str == "L2":
        moves_rtde.L2()
    elif move_str == "D":
        moves_rtde.D()
    elif move_str == "D'":
        moves_rtde.D_prim()
    elif move_str == "D2":
        moves_rtde.D2()

import sys
import os
os.environ['WEBOTS_HOME'] = '/home/jakub/Webots/webots'
webots_python_path = os.path.expanduser('/home/jakub/Webots/webots/lib/controller/python')
if webots_python_path not in sys.path:
    sys.path.append(webots_python_path)

from controller import Supervisor, Motor


def generate_cube(supervisor, size=0.056, x=-0.131, y=0.328, z=0.088):
    old_cube = supervisor.getFromDef('KOSTKA')
    if old_cube is not None:
        old_cube.remove()

    s = size / 2.0
    cube_node_string = f"""
    DEF KOSTKA Solid {{
      translation {x} {y} {z}
      children [
        # Dół (-Z) - Żółty
        Transform {{ translation 0 0 {-s} children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 1 1 0 }} }} geometry Box {{ size {size} {size} 0.001 }} }} ] }}
        # Góra (+Z) - Biały
        Transform {{ translation 0 0 {s} children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 1 1 1 }} }} geometry Box {{ size {size} {size} 0.001 }} }} ] }}
        # Tył (-Y) - Niebieski
        Transform {{ translation 0 {-s} 0 children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 0 0.2 1 }} }} geometry Box {{ size {size} 0.001 {size} }} }} ] }}
        # Przód (+Y) - Zielony
        Transform {{ translation 0 {s} 0 children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 0 0.8 0 }} }} geometry Box {{ size {size} 0.001 {size} }} }} ] }}
        # Lewo (-X) - Pomarańczowy
        Transform {{ translation {-s} 0 0 children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 1 0.5 0 }} }} geometry Box {{ size 0.001 {size} {size} }} }} ] }}
        # Prawo (+X) - Czerwony
        Transform {{ translation {s} 0 0 children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 1 0 0 }} }} geometry Box {{ size 0.001 {size} {size} }} }} ] }}
      ]
      boundingObject Box {{ size {size * 0.99} {size * 0.99} {size * 0.99} }}
      physics Physics {{
        density -1
        mass 0.1
      }}
    }}
    """
    root = supervisor.getRoot()
    root_children_field = root.getField('children')
    root_children_field.importMFNodeFromString(-1, cube_node_string)

    return supervisor.getFromDef('KOSTKA')


def generate_table(supervisor, name, x=-0.131, y=0.328, z=0.0, dx=0.5, dy=0.5, dz=0.03):
    old_table = supervisor.getFromDef(name)
    if old_table is not None:
        old_table.remove()

    table_node_string = f"""
    DEF {name} Solid {{
      translation {x} {y} {z}
      children [
        Shape {{
          appearance Appearance {{
            material Material {{ diffuseColor 0.3 0.3 0.3 }}
          }}
          geometry Box {{ size {dx} {dy} {dz} }}
        }}
      ]
      boundingObject Box {{ size {dx} {dy} {dz} }}
    }}
    """
    root = supervisor.getRoot()
    root.getField('children').importMFNodeFromString(-1, table_node_string)


def create_gripper(supervisor):
    ur3e_node = supervisor.getSelf()
    if ur3e_node is None:
        return

    tool_slot = ur3e_node.getField('toolSlot')
    if tool_slot.getCount() > 0:
        return

    gripper_vrml = "Robotiq2f85Gripper { }"
    tool_slot.importMFNodeFromString(-1, gripper_vrml)


def wait_steps(supervisor, steps_count=30, time_step=16):
    for _ in range(steps_count):
        if supervisor.step(time_step) == -1:
            break


def set_cube_physics(supervisor, cube_node, en=True):
    phys_f = cube_node.getField('physics')
    if not en:
        if phys_f.getSFNode() is not None:
            phys_f.removeSF()
    else:
        if phys_f.getSFNode() is None:
            phys_f.importSFNodeFromString('''
            Physics {
              density -1
              mass 0.1
            }
            ''')
            cube_node.resetPhysics()


def open_gripper_wb(supervisor, position):
    gripper_motor = supervisor.getDevice('ROBOTIQ 2F-85 Gripper::left finger joint')
    if gripper_motor is not None:
        gripper_motor.setPosition(position)
        vacuum = supervisor.getDevice('vacuum gripper')
        vacuum.turnOff()
    wait_steps(supervisor, steps_count=30)


def close_gripper_wb(supervisor, position):
    gripper_motor = supervisor.getDevice('ROBOTIQ 2F-85 Gripper::left finger joint')
    if gripper_motor is not None:
        gripper_motor.setPosition(position)
        vacuum = supervisor.getDevice('vacuum gripper')
        vacuum.turnOn()
    wait_steps(supervisor, steps_count=30)


import time


def main():
    tile_size = 50
    rb_screen = RubikScreen(tile_size)

    white_tiles = [RubikTile(TileColor.WHITE, WallName.UP, i) for i in range(9)]
    green_tiles = [RubikTile(TileColor.GREEN, WallName.FRONT, i) for i in range(9)]
    red_tiles = [RubikTile(TileColor.RED, WallName.RIGHT, i) for i in range(9)]
    blue_tiles = [RubikTile(TileColor.BLUE, WallName.BACK, i) for i in range(9)]
    orange_tiles = [RubikTile(TileColor.ORANGE, WallName.LEFT, i) for i in range(9)]
    yellow_tiles = [RubikTile(TileColor.YELLOW, WallName.DOWN, i) for i in range(9)]

    # 10 -> 0
    # 12, 6, 13 -> 1
    # 3, 2 -> 2
    # 5, 7, 9 -> 3
    # 11 -> 4
    # 4 -> 5

    # img_nr = 7
    # wall_deg_list = [0 for i in range(6)]
    # if img_nr == 2:
    #     wall_deg_list = [2, 2, 1, 0, 0, 2]
    # elif img_nr == 3:
    #     wall_deg_list = [3, 3, 3, 3, 3, 3]
    # elif img_nr == 4:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 5:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 6:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 7:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 8:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 9:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 10:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 11:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 12:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    # elif img_nr == 13:
    #     wall_deg_list = [3, 3, 3, 3, 3, 0]
    #
    # tile_colors_1 = detect_wall(f'photos/{img_nr}/image0.jpeg', wall_deg_list[0])
    # tile_colors_2 = detect_wall(f'photos/{img_nr}/image1.jpeg', wall_deg_list[1])
    # tile_colors_3 = detect_wall(f'photos/{img_nr}/image2.jpeg', wall_deg_list[2])
    # tile_colors_4 = detect_wall(f'photos/{img_nr}/image3.jpeg', wall_deg_list[3])
    # tile_colors_5 = detect_wall(f'photos/{img_nr}/image4.jpeg', wall_deg_list[4])
    # tile_colors_6 = detect_wall(f'photos/{img_nr}/image5.jpeg', wall_deg_list[5])
    #
    # wall_deg_list = [3, 3, 3, 3, 3, 3]
    # tile_colors_1 = detect_wall(f'cam_images/wall_0.jpg', wall_deg_list[0])
    # tile_colors_2 = detect_wall(f'cam_images/wall_1.jpg', wall_deg_list[1], print_logs=True)
    # tile_colors_3 = detect_wall(f'cam_images/wall_2.jpg', wall_deg_list[2])
    # tile_colors_4 = detect_wall(f'cam_images/wall_3.jpg', wall_deg_list[3])
    # tile_colors_5 = detect_wall(f'cam_images/wall_4.jpg', wall_deg_list[4])
    # tile_colors_6 = detect_wall(f'cam_images/wall_5.jpg', wall_deg_list[5])

    # cap = cv2.VideoCapture('http://192.168.101.107:4747/video')
    # cap = cv2.VideoCapture(1)
    # walls_scanned = 0
    # time_interval = 5.0
    # wall_deg_list = [0, 0, 0, 0, 0, 1]
    # scan_time = time.time()
    # tile_colors_list = []
    # while walls_scanned < 6:
    #     ret, frame = cap.read()
    #     if not ret:
    #         break
    #     time_lapse = time.time() - scan_time
    #     err = False
    #     if time_lapse >= time_interval:
    #         temp_file_name = f"cam_images/wall_{walls_scanned}.jpg"
    #         cv2.imwrite(temp_file_name, frame)
    #         print(f"Analiza ścianki nr: {walls_scanned}")
    #         try:
    #             colors = detect_wall(temp_file_name, wall_deg=wall_deg_list[walls_scanned])
    #             tile_colors_list.append(colors)
    #             print(f"Zeskanowano ściankę nr {walls_scanned}\n")
    #
    #             walls_scanned += 1
    #             scan_time = time.time()
    #         except Exception as e:
    #             err = True
    #             print(f"Błąd analizy: {e}\n")
    #     else:
    #         cv2.putText(frame, f"Skan za: {round(time_interval - time_lapse, 1)}s (Zeskanowano {walls_scanned}/6)",
    #                     (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    #         cv2.imshow("Obraz z kamery", frame)
    #         cv2.waitKey(1)
    #
    # cap.release()
    # cv2.destroyAllWindows()
    #
    # tile_colors_1, tile_colors_2, tile_colors_3, tile_colors_4, tile_colors_5, tile_colors_6 = tile_colors_list
    # mid_colors = np.array([tile_colors_1[4], tile_colors_2[4], tile_colors_3[4], tile_colors_4[4],
    #                        tile_colors_5[4], tile_colors_6[4]])
    #
    # tiles_list = np.array(
    #     [tile_colors_1, tile_colors_2, tile_colors_3, tile_colors_4, tile_colors_5, tile_colors_6])
    # # print(tiles_list)
    # tiles_list = rotate_to_white_top(tiles_list, mid_colors)
    # tile_colors_1,detach_cube()
    # tile_colors_2, tile_colors_3, tile_colors_4, tile_colors_5, tile_colors_6 = tiles_list
    #
    # tiles_up = [RubikTile(tile_colors_1[i], WallName.UP, i) for i in range(9)]
    # tiles_front = [RubikTile(tile_colors_2[i], WallName.FRONT, i) for i in range(9)]
    # tiles_right = [RubikTile(tile_colors_3[i], WallName.RIGHT, i) for i in range(9)]
    # tiles_back = [RubikTile(tile_colors_4[i], WallName.BACK, i) for i in range(9)]
    # tiles_left = [RubikTile(tile_colors_5[i], WallName.LEFT, i) for i in range(9)]
    # tiles_down = [RubikTile(tile_colors_6[i], WallName.DOWN, i) for i in range(9)]
    # tiles_list = np.array([tiles_up, tiles_front, tiles_right, tiles_back, tiles_left, tiles_down])
    # # for wall in tiles_list:
    # #     for tile in wall:
    # #         print(tile.color)
    #
    # # tiles_list = np.array([white_tiles, green_tiles, red_tiles, blue_tiles, orange_tiles, yellow_tiles])
    # rb_cube = RubikCube(tiles_list)
    #
    # # rb_cube = convert_from_kociemba('DRLUUBFBRBLURRLRUBLRDDFDLFUFUFFDBRDUBRUFLLFDDBFLUBLRBD')
    # rb_screen.draw_cube(rb_cube)
    # rb_screen.show()
    # cv2.waitKey(3000)
    #
    # cube_kociemba = convert_to_kociemba(rb_cube)
    # moves = kociemba.solve(cube_kociemba)
    # moves_sequence(rb_cube, rb_screen, moves, 250)
    # cv2.waitKey(3000)
    #
    # print(f"Lista ruchów: \n {moves}")

    # ------------- UR3 MOVES ---------------

    supervisor = Supervisor()
    time_step = int(supervisor.getBasicTimeStep())

    JOINT_NAMES = [
        'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
        'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
    ]
    motors = [supervisor.getDevice(name) for name in JOINT_NAMES]

    def sync_webots_with_rtde():
        while True:
            try:
                act_q_rad = moves_rtde.rtde_r.getActualQ()

                for motor, angle in zip(motors, act_q_rad):
                    if motor is not None:
                        # motor.setVelocity(motor.getMaxVelocity())
                        # motor.setAvailableTorque(motor.getMaxTorque())
                        motor.setPosition(angle)

                time.sleep(0.001)
            except Exception as e:
                pass

    # stand_1 = generate_stand(RDK, x=0, y=328, z=-10, dx=1000, dy=160, dz=30)
    # stand_2 = generate_stand(RDK, x=0, y=272, z=20, dx=1000, dy=50, dz=30)
    # stand_3 = generate_stand(RDK, x=0, y=384, z=20, dx=1000, dy=50, dz=30)
    # stand_4 = generate_stand(RDK, x=331, y=328, z=20, dx=338, dy=62, dz=30)
    # stand_5 = generate_stand(RDK, x=-200, y=328, z=20, dx=600, dy=62, dz=30)
    cube = generate_cube(supervisor, size=0.056, x=-0.131, y=0.328, z=0.09)
    generate_table(supervisor, 'PLANSZA_1', x=0, y=0.328, z=0.015, dx=1, dy=0.16, dz=0.03)
    generate_table(supervisor, 'PLANSZA_2', x=0, y=0.272, z=0.044, dx=1, dy=0.05, dz=0.028)
    generate_table(supervisor, 'PLANSZA_3', x=0, y=0.384, z=0.044, dx=1, dy=0.05, dz=0.028)
    generate_table(supervisor, 'PLANSZA_4', x=0.331, y=0.328, z=0.044, dx=0.338, dy=0.062, dz=0.028)
    generate_table(supervisor, 'PLANSZA_5', x=-0.2, y=0.328, z=0.044, dx=0.6, dy=0.062, dz=0.028)
    # generate_table(supervisor, 'jd', x=-0.131, y=-0.437524, z=0.125, dx=0.05, dy=0.05, dz=0.25)
    create_gripper(supervisor)

    moves_rtde.go_home(supervisor, motors)

    moves_rtde.open_gripper(supervisor)

    moves = "U"
    moves = moves.split()
    for mv in moves:
        robot_move(mv, supervisor, motors, cube)
        act_rad = moves_rtde.rtde_r.getActualQ()
        print(f"Wykonano ruch: {mv}. Aktualna pozycja robota: {act_rad}\n")

    while supervisor.step(time_step) != -1:
        moves_rtde.sync_step(supervisor, motors, time_step)
        pass

if __name__ == "__main__":
    main()


# Znane problemy:
# ---> Przy zbyt odległej kostce - detekcja problematyczna
# ---> Obraz z kamery nie powinien być obrócony o więcej niż 45 stopni
# ---> Problemy z ekstrapolacją przy 6 znalezionych kafelkach - problemy z identyfikacją minimów lokalnych
#       (przerwy między kafelkami)
# ---> grupowanie (klasteryzacja) kafelków - możliwe znalezienie zbyt małej liczby kafelków