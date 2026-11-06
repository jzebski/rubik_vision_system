import cv2
import numpy as np

# import moves_rtde
import rubik_vision_2
# from rtde_config import rtde_r, rtde_c, rtde_i_o
from rubik_screen import RubikScreen
from rubik_tile import RubikTile
from rubik_cube import RubikCube
from tile_color import TileColor
from wall_name import WallName

from copy import deepcopy
import json

# import moves_rtde
import pyrealsense2 as rs

import kociemba
import time

from rubik_vision_2 import detect_wall_fs, rotate_wall, glob_tiles_list


SIM = False
JOINT = True
ASYNC = False
SPEED = 0.8
ACCELERATION = 0.5
PREPARE_CUBE_PARAMETERS = False


if SIM:
    import moves_rtde_wb
    from rubik_webots import Supervisor, Motor, generate_table, generate_cube, create_gripper


def test_vision(tests_nr, tests_chosen=None):
    wall_deg_list = [0 for i in range(6)]
    walls_failed = 0
    tests_failed = 0

    if tests_chosen is None:
        tests = [i+1 for i in range(tests_nr)]

    else:
        tests = tests_chosen.copy()

    all_tests = len(tests)
    all_walls = all_tests * 6

    start = time.time()
    for i in tests:
        img_nr = i
        flag = False
        if img_nr == 2:
            wall_deg_list = [2, 2, 1, 0, 0, 2]
        elif img_nr == 3:
            wall_deg_list = [3, 3, 3, 3, 3, 3]
        elif img_nr == 4:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 5:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 6:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 7:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 8:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 9:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 10:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 11:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 12:
            wall_deg_list = [3, 3, 3, 3, 3, 0]
        elif img_nr == 13:
            wall_deg_list = [3, 3, 3, 3, 3, 0]

        tile_colors = [0 for _ in range(6)]
        for j in range(6):
            try:
                tile_colors[j] = detect_wall_fs(f'photos/{img_nr}/image{j}.jpeg', wall_deg_list[j])
            except Exception as e:
                print(f" !!! TEST {i}, ścianka {j} - BŁĄD: {e}")
                walls_failed += 1
                flag = True
            else:
                print(f"TEST {i}, ścianka {j} - detekcja OK")

        if flag:
            print(f"\n !!! TEST {i} - detekcja BŁĄD\n")
            tests_failed += 1
        else:
            tiles_arr = np.array(tile_colors)
            mid_colors = tiles_arr[:, 4]

            tiles_arr = rotate_to_white_top(tiles_arr, mid_colors)
            walls = [WallName.UP, WallName.FRONT, WallName.RIGHT, WallName.BACK, WallName.LEFT, WallName.DOWN]
            tiles_by_wall = [0 for _ in range(6)]
            for j in range(6):
                tiles_by_wall[j] = [RubikTile(tiles_arr[j, k], walls[j], k) for k in range(9)]

            rb_cube = RubikCube(tiles_by_wall)

            cube_kociemba = convert_to_kociemba(rb_cube)
            try:
                _ = kociemba.solve(cube_kociemba)
            except Exception as e:
                print(f"\n !!! TEST {i} - rozwiązanie BŁĄD: {e}\n")
                tests_failed += 1
            else:
                print(f"\nTEST {i} - rozwiązanie OK\n")

    stop = time.time()

    print("\n----------------------------------\n")
    print(f"Ścianki poprawne: {all_walls - walls_failed}/{all_walls}")
    print(f"Rozwiązania poprawne: {all_tests - tests_failed}/{all_tests}")

    print(f"Czas analizy jednej ścianki: {(stop - start)/all_walls} sekundy ")


def test_gripper(digital_out_nr=0):
    rtde_i_o.setStandardDigitalOut(digital_out_nr, False)
    time.sleep(1)
    rtde_i_o.setStandardDigitalOut(digital_out_nr, True)
    time.sleep(1)
    rtde_i_o.setStandardDigitalOut(digital_out_nr, False)
    print("Sukces!!! Chwytak gotowy do działania")


def test_camera(pipeline, zoom=2.0, y_up_offset=100, y_down_offset=100, x_right_offset=150, x_left_offset=150):
    while True:
        frames = pipeline.wait_for_frames()
        col_frame = frames.get_color_frame()
        frame = np.asanyarray(col_frame.get_data())

        h, w, _ = frame.shape
        start_y, end_y = int(h / 2 - y_up_offset), int(h / 2 + y_down_offset)
        start_x, end_x = int(w / 2 - x_left_offset), int(w / 2 + x_right_offset)

        frame_cut = frame[start_y:end_y, start_x:end_x]

        frame_detailed = cv2.resize(frame_cut, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

        cv2.imshow("Obraz z kamery RealSense", frame_detailed)
        cv2.waitKey(1)


def test_real_robot():
    try:
        print("Połączono pomyślnie z robotem")
        act_q = rtde_r.getActualQ()
        print("Aktualne pozycje przegubów", act_q)

        act_q[0] += 0.4
        velocity = 0.3
        acceleration = 0.3

        rtde_c.moveJ(act_q, velocity, acceleration)
        print("\nSukces!!! Robot osiągnął cel")
        print("Aktualna pozycja przegubów: ", rtde_r.getActualQ())

    except Exception as e:
        print("Błąd: ", e)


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
            new_tiles_list[3] = rotate_wall(tiles_list[0], 2)           # BLUE
            new_tiles_list[0] = rotate_wall(tiles_list[1], 0)           # WHITE
            new_tiles_list[2] = rotate_wall(tiles_list[2], 3)           # RED
            new_tiles_list[5] = rotate_wall(tiles_list[3], 2)           # YELLOW
            new_tiles_list[4] = rotate_wall(tiles_list[4], 1)           # ORANGE
            new_tiles_list[1] = rotate_wall(tiles_list[5], 0)           # GREEN
            new_mid_colors[3] = mid_colors[0]           # BLUE
            new_mid_colors[0] = mid_colors[1]           # WHITE
            new_mid_colors[5] = mid_colors[3]           # YELLOW
            new_mid_colors[1] = mid_colors[5]           # GREEN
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
            if white_loc in [0, 2]:
                ret_tiles_list[0] = rotate_wall(new_tiles_list[0], 2)
                ret_tiles_list[3] = rotate_wall(new_tiles_list[1], 0)
                ret_tiles_list[4] = rotate_wall(new_tiles_list[2], 0)
                ret_tiles_list[1] = rotate_wall(new_tiles_list[3], 0)
                ret_tiles_list[2] = rotate_wall(new_tiles_list[4], 0)
                ret_tiles_list[5] = rotate_wall(new_tiles_list[5], 2)
            elif white_loc == 4:
                ret_tiles_list[0] = rotate_wall(new_tiles_list[0], 0)
                ret_tiles_list[3] = rotate_wall(new_tiles_list[1], 0)
                ret_tiles_list[4] = rotate_wall(new_tiles_list[2], 2)
                ret_tiles_list[1] = rotate_wall(new_tiles_list[3], 0)
                ret_tiles_list[2] = rotate_wall(new_tiles_list[4], 2)
                ret_tiles_list[5] = rotate_wall(new_tiles_list[5], 0)
            elif white_loc == 5:
                ret_tiles_list[0] = rotate_wall(new_tiles_list[0], 0)
                ret_tiles_list[3] = rotate_wall(new_tiles_list[1], 0)
                ret_tiles_list[4] = rotate_wall(new_tiles_list[2], 0)
                ret_tiles_list[1] = rotate_wall(new_tiles_list[3], 0)
                ret_tiles_list[2] = rotate_wall(new_tiles_list[4], 0)
                ret_tiles_list[5] = rotate_wall(new_tiles_list[5], 0)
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


def robot_move_wb(move_str, supervisor, motors, cube, joint_mode):
    if move_str == "U":
        moves_rtde_wb.U(supervisor, motors, cube, joint_mode)
    elif move_str == "U'":
        moves_rtde_wb.U_prim(supervisor, motors, cube, joint_mode)
    elif move_str == "U2":
        moves_rtde_wb.U2(supervisor, motors, cube, joint_mode)
    elif move_str == "F":
        moves_rtde_wb.F(supervisor, motors, cube, joint_mode)
    elif move_str == "F'":
        moves_rtde_wb.F_prim(supervisor, motors, cube, joint_mode)
    elif move_str == "F2":
        moves_rtde_wb.F2(supervisor, motors, cube, joint_mode)
    elif move_str == "R":
        moves_rtde_wb.R(supervisor, motors, cube, joint_mode)
    elif move_str == "R'":
        moves_rtde_wb.R_prim(supervisor, motors, cube, joint_mode)
    elif move_str == "R2":
        moves_rtde_wb.R2(supervisor, motors, cube, joint_mode)
    elif move_str == "B":
        moves_rtde_wb.B(supervisor, motors, cube, joint_mode)
    elif move_str == "B'":
        moves_rtde_wb.B_prim(supervisor, motors, cube, joint_mode)
    elif move_str == "B2":
        moves_rtde_wb.B2(supervisor, motors, cube, joint_mode)
    elif move_str == "L":
        moves_rtde_wb.L(supervisor, motors, cube, joint_mode)
    elif move_str == "L'":
        moves_rtde_wb.L_prim(supervisor, motors, cube, joint_mode)
    elif move_str == "L2":
        moves_rtde_wb.L2(supervisor, motors, cube, joint_mode)
    elif move_str == "D":
        moves_rtde_wb.D(supervisor, motors, cube, joint_mode)
    elif move_str == "D'":
        moves_rtde_wb.D_prim(supervisor, motors, cube, joint_mode)
    elif move_str == "D2":
        moves_rtde_wb.D2(supervisor, motors, cube, joint_mode)


def robot_move(move_str, joint_mode, vel, acc, async_mode, rotate=True):
    if move_str == "U":
        moves_rtde.U(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "U'":
        moves_rtde.U_prim(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "U2":
        moves_rtde.U2(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "F":
        moves_rtde.F(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "F'":
        moves_rtde.F_prim(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "F2":
        moves_rtde.F2(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "R":
        moves_rtde.R(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "R'":
        moves_rtde.R_prim(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "R2":
        moves_rtde.R2(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "B":
        moves_rtde.B(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "B'":
        moves_rtde.B_prim(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "B2":
        moves_rtde.B2(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "L":
        moves_rtde.L(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "L'":
        moves_rtde.L_prim(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "L2":
        moves_rtde.L2(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "D":
        moves_rtde.D(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "D'":
        moves_rtde.D_prim(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)
    elif move_str == "D2":
        moves_rtde.D2(joint_mode, vel, acc, async_mode=async_mode, rotate=rotate)


def ensure_proper_cube_start_rotation(first_mv, second_mv, joint_mode, vel, acc, async_mode):
    robot_move(first_mv, joint_mode=JOINT, vel=SPEED, acc=ACCELERATION, async_mode=ASYNC, rotate=False)
    moves_rtde.rotate_green_wall_to_front(second_mv, joint_mode=joint_mode, speed=vel, acceleration=acc,
                                          async_mode=async_mode)


def cube_colors(start_colors, move):
    colors = [None for _ in range(6) ]
    final_colors = [None for _ in range(6)]
    if 'U' in move:
        final_colors = start_colors.copy()
    else:
        if 'B' in move:
            colors = start_colors.copy()
        elif 'L' in move:
            colors[0] = start_colors[0]
            colors[1] = start_colors[2]
            colors[2] = start_colors[3]
            colors[3] = start_colors[4]
            colors[4] = start_colors[1]
            colors[5] = start_colors[5]
        elif 'R' in move:
            colors[0] = start_colors[0]
            colors[1] = start_colors[4]
            colors[2] = start_colors[1]
            colors[3] = start_colors[2]
            colors[4] = start_colors[3]
            colors[5] = start_colors[5]
        elif 'F' in move:
            colors[0] = start_colors[0]
            colors[1] = start_colors[3]
            colors[2] = start_colors[4]
            colors[3] = start_colors[1]
            colors[4] = start_colors[2]
            colors[5] = start_colors[5]
        elif 'D' in move:
            colors[0] = start_colors[3]
            colors[1] = start_colors[0]
            colors[2] = start_colors[2]
            colors[3] = start_colors[5]
            colors[4] = start_colors[4]
            colors[5] = start_colors[1]

        final_colors[0] = colors[3]
        final_colors[1] = colors[0]
        final_colors[2] = colors[2]
        final_colors[3] = colors[5]
        final_colors[4] = colors[4]
        final_colors[5] = colors[1]

    return final_colors


def first_move(cb_colors, print_logs=False):
    if print_logs:
        print("Startowe obrócenie kostki: biały do góry i zielony do przodu: ... \n")
    move_first = decide_move_based_on_act_cube_rotation(cb_colors, 'U')
    if print_logs:
        print("Pierwszy ruch: ", move_first)
    cb_colors = cube_colors(cb_colors, move_first)
    move_second = decide_move_based_on_act_cube_rotation(cb_colors, 'B')
    cb_colors = cube_colors(cb_colors, move_second)
    for _ in range(3):
        cb_colors = cube_colors(cb_colors, 'B')
    if print_logs:
        print("Drugi ruch: ", move_second)
        print("Kolory środków (po obróceniu startowym )", cb_colors)
    ensure_proper_cube_start_rotation(move_first, move_second, joint_mode=JOINT, vel=SPEED, acc=ACCELERATION,
                                      async_mode=ASYNC)


def decide_move_based_on_act_cube_rotation(cb_colors, mv):
    mv_first_char = mv[0]
    if len(mv) > 1:
        mv_second_char = mv[1]
    else:
        mv_second_char = ''
    cb_colors = np.array(cb_colors)
    color_map = {"U": TileColor.WHITE, "F": TileColor.GREEN, "R": TileColor.RED, "B": TileColor.BLUE,
                 "L": TileColor.ORANGE, "D": TileColor.YELLOW}
    color_enum = {i : key for i, key in enumerate(color_map.keys())}

    next_top_pos = np.where(cb_colors == color_map[mv_first_char])[0][0]
    return color_enum[next_top_pos] + mv_second_char


def main():
    tile_size = 50
    rb_screen = RubikScreen(tile_size)
    prepare_cube_params = PREPARE_CUBE_PARAMETERS


    # ----- TEST CHWYTAKA -----
    # digital_out_nr = 0
    # test_gripper(5)


    # ---- Kod pomocniczy do generowania rozwiązanej kostki ----
    # white_tiles = [RubikTile(TileColor.WHITE, WallName.UP, i) for i in range(9)]
    # green_tiles = [RubikTile(TileColor.GREEN, WallName.FRONT, i) for i in range(9)]
    # red_tiles = [RubikTile(TileColor.RED, WallName.RIGHT, i) for i in range(9)]
    # blue_tiles = [RubikTile(TileColor.BLUE, WallName.BACK, i) for i in range(9)]
    # orange_tiles = [RubikTile(TileColor.ORANGE, WallName.LEFT, i) for i in range(9)]
    # yellow_tiles = [RubikTile(TileColor.YELLOW, WallName.DOWN, i) for i in range(9)]
    #
    # tiles_list = np.array([white_tiles, green_tiles, red_tiles, blue_tiles, orange_tiles, yellow_tiles])


    # -------------- TEST dla kamery Internetowej (z telefonu) ----------------
    # # wall_deg_list = [3, 3, 3, 3, 3, 3]
    # # tile_colors_1 = detect_wall(f'cam_images/wall_0.jpg', wall_deg_list[0])
    # # tile_colors_2 = detect_wall(f'cam_images/wall_1.jpg', wall_deg_list[1])
    # # tile_colors_3 = detect_wall(f'cam_images/wall_2.jpg', wall_deg_list[2])
    # # tile_colors_4 = detect_wall(f'cam_images/wall_3.jpg', wall_deg_list[3])
    # # tile_colors_5 = detect_wall(f'cam_images/wall_4.jpg', wall_deg_list[4])
    # # tile_colors_6 = detect_wall(f'cam_images/wall_5.jpg', wall_deg_list[5])
    # #
    # # cap = cv2.VideoCapture('http://192.168.101.107:4747/video')
    # # cap = cv2.VideoCapture(1)
    # # walls_scanned = 0
    # # time_interval = 5.0
    # # wall_deg_list = [0, 0, 0, 0, 0, 1]
    # # scan_time = time.time()
    # # tile_colors_list = []
    # # while walls_scanned < 6:
    # #     ret, frame = cap.read()
    # #     if not ret:
    # #         break
    # #     time_lapse = time.time() - scan_time
    # #     err = False
    # #     if time_lapse >= time_interval:
    # #         temp_file_name = f"cam_images/wall_{walls_scanned}.jpg"
    # #         cv2.imwrite(temp_file_name, frame)
    # #         print(f"Analiza ścianki nr: {walls_scanned}")
    # #         try:
    # #             colors = detect_wall(temp_file_name, wall_deg=wall_deg_list[walls_scanned])
    # #             tile_colors_list.append(colors)
    # #             print(f"Zeskanowano ściankę nr {walls_scanned}\n")
    # #
    # #             walls_scanned += 1
    # #             scan_time = time.time()
    # #         except Exception as e:
    # #             err = True
    # #             print(f"Błąd analizy: {e}\n")
    # #     else:
    # #         cv2.putText(frame, f"Skan za: {round(time_interval - time_lapse, 1)}s (Zeskanowano {walls_scanned}/6)",
    # #                     (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    # #         cv2.imshow("Obraz z kamery", frame)
    # #         cv2.waitKey(1)
    # #
    # # cap.release()
    # # cv2.destroyAllWindows()
    # #


    # ------------------- TEST dla kamery Realsense D455  ---------------------
    # wall_deg_list = [3, 3, 3, 3, 3, 3]
    # tile_colors_1 = detect_wall(f'cam_images/wall_0.jpg', wall_deg_list[0])
    # tile_colors_2 = detect_wall(f'cam_images/wall_1.jpg', wall_deg_list[1])
    # tile_colors_3 = detect_wall(f'cam_images/wall_2.jpg', wall_deg_list[2])
    # tile_colors_4 = detect_wall(f'cam_images/wall_3.jpg', wall_deg_list[3])
    # tile_colors_5 = detect_wall(f'cam_images/wall_4.jpg', wall_deg_list[4])
    # tile_colors_6 = detect_wall(f'cam_images/wall_5.jpg', wall_deg_list[5])


    # # -------------------------------------- ODKOMENTOWAĆ --------------------------------------------
    # # -------------- SYSTEM WIZYJNY ----------------
    # pipeline = rs.pipeline()
    # conf = rs.config()
    #
    # # Ustawienia transmisji wideo
    # conf.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)
    #
    # # Uruchomienie kamery
    # pipeline.start(conf)
    #
    # # --------------- TEST KAMERY -----------------
    # # test_camera(pipeline, zoom=2.0, y_up_offset=200, y_down_offset=40, x_left_offset=180, x_right_offset=180)
    #
    # wall_deg_list = [3, 1, 1, 1, 1, 3]
    #
    # if prepare_cube_params:
    #     def camera_cap_prepare():
    #         return rubik_vision_2.prepare_before_start(pipeline)
    #
    #     cam_roi, cube_edge, cube_ang = moves_rtde.prepare_before_start_moves(camera_cap_prepare, speed=0.4,
    #                                                                          acceleration=0.3, async_mode=False)
    #
    #     cube_data = {'cam_roi': cam_roi, 'cube_edge': cube_edge, 'cube_ang': cube_ang}
    #     with open('cube_params.json', 'w') as f:
    #         json.dump(cube_data, f)
    #
    #     print("Sukces - pobrano parametry kostki na obrazie z kamery")
    #     print("Kończenie pracy robota ...")
    #     return 0
    # else:
    #     with open('cube_params.json', 'r') as f:
    #         cube_data = json.load(f)
    #
    #     cam_roi = cube_data['cam_roi']
    #     cube_edge = cube_data['cube_edge']
    #     cube_ang = cube_data['cube_ang']
    #
    # def camera_cap(walls_scanned, wall_degs, c_roi, c_edge, c_ang):
    #     try:
    #         return rubik_vision_2.scan_wall_with_cam(pipeline, walls_scanned, wall_degs, c_roi, c_edge, c_ang)
    #     except Exception:
    #         return False
    #
    # try:
    #     success_flag = moves_rtde.move_to_camera(camera_cap, wall_deg_list, cam_roi, cube_edge, cube_ang, speed=1,
    #                                              acceleration=0.5, async_mode=False)
    #     if not success_flag:
    #         print("Kończenie pracy robota ...")
    # except Exception as e:
    #     print("Błąd: ", e)
    #
    # print("Wszystkie kolory kostki: ")
    # for wall in glob_tiles_list:
    #     print(wall)
    #
    # pipeline.stop()
    # cv2.destroyAllWindows()

    # tile_colors_1, tile_colors_2, tile_colors_3, tile_colors_4, tile_colors_5, tile_colors_6 = tile_colors_list
    # mid_colors = np.array([tile_colors_1[4], tile_colors_2[4], tile_colors_3[4], tile_colors_4[4],
    #                        tile_colors_5[4], tile_colors_6[4]])

    tile_colors_O = [TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE,
                     TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED]
    tile_colors_B = [TileColor.ORANGE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE,
                     TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.GREEN]
    tile_colors_Y = [TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW,
                     TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.RED]
    tile_colors_G = [TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.GREEN,
                     TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE]
    tile_colors_W = [TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE,
                     TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.RED]
    tile_colors_R = [TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.RED,
                     TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW]

    glob_tiles_list = [rotate_wall(tile_colors_O, 0),
                       rotate_wall(tile_colors_B, 0),
                       rotate_wall(tile_colors_Y, 0),
                       rotate_wall(tile_colors_G, 0),
                       rotate_wall(tile_colors_W, 0),
                       rotate_wall(tile_colors_R, 0)
                       ]

    cv2.waitKey(0)

    mid_colors = np.array([glob_tiles_list[0][4], glob_tiles_list[1][4], glob_tiles_list[2][4], glob_tiles_list[3][4],
                           glob_tiles_list[4][4], glob_tiles_list[5][4]])


    # tiles_list = np.array(
    #     [tile_colors_1, tile_colors_2, tile_colors_3, tile_colors_4, tile_colors_5, tile_colors_6])

    tiles_list = glob_tiles_list.copy()
    tiles_list = rotate_to_white_top(tiles_list, mid_colors)
    tile_colors_1, tile_colors_2, tile_colors_3, tile_colors_4, tile_colors_5, tile_colors_6 = tiles_list

    tiles_up = [RubikTile(tile_colors_1[i], WallName.UP, i) for i in range(9)]
    tiles_front = [RubikTile(tile_colors_2[i], WallName.FRONT, i) for i in range(9)]
    tiles_right = [RubikTile(tile_colors_3[i], WallName.RIGHT, i) for i in range(9)]
    tiles_back = [RubikTile(tile_colors_4[i], WallName.BACK, i) for i in range(9)]
    tiles_left = [RubikTile(tile_colors_5[i], WallName.LEFT, i) for i in range(9)]
    tiles_down = [RubikTile(tile_colors_6[i], WallName.DOWN, i) for i in range(9)]
    tiles_list = np.array([tiles_up, tiles_front, tiles_right, tiles_back, tiles_left, tiles_down])

    rb_cube = RubikCube(tiles_list)

    # ---- Przykładowa konwersja odwrotna - notacja Kociemby -> macierz barw kafelków
    # rb_cube = convert_from_kociemba('DRLUUBFBRBLURRLRUBLRDDFDLFUFUFFDBRDUBRUFLLFDDBFLUBLRBD')

    rb_screen.draw_cube(rb_cube)
    rb_screen.show()
    print("\nSprawdź poprawność detekcji barw kostki i wciśnij Enter, aby przejść dalej ...")
    cv2.waitKey(0)

    cube_kociemba = convert_to_kociemba(rb_cube)
    moves = kociemba.solve(cube_kociemba)
    moves_sequence(rb_cube, rb_screen, moves, 250)
    cv2.waitKey(0)

    cube_colors_prev = [mid_colors[1], mid_colors[0], mid_colors[4], mid_colors[5], mid_colors[2], mid_colors[3]]
    print("xd_", cube_colors_prev)
    first_move(cube_colors_prev)

    moves = moves.split()
    colors = [TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW]
    mv = moves[0]
    for i in range(len(moves)):
        colors = cube_colors(colors, mv)
        next_mv = moves[(i + 1) % len(moves)]
        mv = decide_move_based_on_act_cube_rotation(colors, next_mv)

    print(f"\nLista ruchów: \n {moves}")
    print("\n", colors)


    # # ------------ PRZYKŁADOWY TEST SYSTEMU WIZYJNEGO NA STATYCZNYM OBRAZIE ------------
    # test_vision(13)


    # # ------------- UR3 MOVES ---------------
    #
    # sim = SIM
    # joint_mode = JOINT
    # async_mode = ASYNC
    # speed = SPEED
    # acceleration = ACCELERATION
    # time_step = 0
    # supervisor = None
    # motors = None
    # cube = None
    # if sim:               # GENEROWANIE MAPY I ROBOTA W SYMULACJI
    #     supervisor = Supervisor()
    #     time_step = int(supervisor.getBasicTimeStep())
    #
    #     JOINT_NAMES = [
    #         'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    #         'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
    #     ]
    #     motors = [supervisor.getDevice(name) for name in JOINT_NAMES]
    #
    #     moves_rtde_wb.go_home(supervisor, motors)
    #     moves_rtde_wb.open_gripper(supervisor)
    #
    #     cube = generate_cube(supervisor, size=0.056, x=-0.25, y=0.328, z=0.09)
    #     generate_table(supervisor, 'PLANSZA_1', x=0, y=0.328, z=0.015, dx=1, dy=0.16, dz=0.03)
    #     generate_table(supervisor, 'PLANSZA_2', x=0, y=0.272, z=0.044, dx=1, dy=0.05, dz=0.028)
    #     generate_table(supervisor, 'PLANSZA_3', x=0, y=0.384, z=0.044, dx=1, dy=0.05, dz=0.028)
    #     generate_table(supervisor, 'PLANSZA_4', x=0.331, y=0.328, z=0.044, dx=0.338, dy=0.062, dz=0.028)
    #     generate_table(supervisor, 'PLANSZA_5', x=-0.2, y=0.328, z=0.044, dx=0.6, dy=0.062, dz=0.028)
    #     create_gripper(supervisor)
    #
    # else:
    #     moves_rtde.go_start_pose(speed, acceleration)
    #     print("\nAktualna pozycja TCP: ")
    #     print(rtde_r.getActualTCPPose())
    #     print("\nAktualne kąty na przegubach: ")
    #     print(rtde_r.getActualQ())
    #     moves_rtde.open_gripper()
    #
    # colors = [TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW]
    # # moves = "D'"
    # moves = moves.split()
    # mv = moves[0]
    # for i in range(len(moves)):
    #     if sim:
    #         robot_move_wb(mv, supervisor, motors, cube, joint_mode)
    #         act_rad = moves_rtde_wb.rtde_r.getActualQ()
    #         act_tcp = moves_rtde.rtde_r.getActualTCPPose()
    #     else:
    #         if i == 0:
    #             pass
    #         robot_move(mv, joint_mode, speed, acceleration, async_mode)
    #         act_rad = moves_rtde.rtde_r.getActualQ()
    #         act_tcp = moves_rtde.rtde_r.getActualTCPPose()
    #
    #     colors = cube_colors(colors, mv)
    #     print("\nAktualna lista kolorów: ", colors)
    #
    #     print(f"\nWykonano ruch: {mv}\nAktualna pozycja TCP : {act_tcp}\nAktualne kąty jointów (rad): {act_rad}")
    #     next_mv = moves[(i + 1) % len(moves)]
    #     mv = decide_move_based_on_act_cube_rotation(colors, next_mv)
    #
    # if sim:
    #     while supervisor.step(time_step) != -1:
    #         moves_rtde_wb.sync_step(supervisor, motors, time_step)
    #         pass


    # ---------- Skrypt testowy na rzeczywistym robocie ----------
    # test_real_robot()
    # test_gripper()
    # robot_move("U", joint_mode=True, async_mode=True)


if __name__ == "__main__":
    main()


# Znane problemy:
# ---> Przy zbyt odległej kostce - detekcja problematyczna
# ---> Obraz z kamery nie powinien być obrócony o więcej niż 45 stopni
# ---> Problemy z ekstrapolacją przy 6 znalezionych kafelkach - problemy z identyfikacją minimów lokalnych
#       (przerwy między kafelkami)
# ---> grupowanie (klasteryzacja) kafelków - możliwe znalezienie zbyt małej liczby kafelków