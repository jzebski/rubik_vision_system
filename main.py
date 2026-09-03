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

from robodk.robolink import Robolink, ITEM_TYPE_ROBOT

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


RDK = Robolink()
robot_rdk = RDK.Item('UR3e', ITEM_TYPE_ROBOT)


def update_robodk_position():
    while True:
        try:
            act_q_rad = moves_rtde.rtde_r.getActualQ()
            act_q_deg = [math.degrees(angle) for angle in act_q_rad]

            robot_rdk.setJoints(act_q_deg)
            time.sleep(0.02)
        except Exception as e:
            print("Błąd aktualizacji pozycji:", e)
            break


def robot_move(move_str, cube_away):
    if move_str == "U":
        moves_rtde.U(cube_away)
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


from robodk.robolink import *  # Interfejs API RoboDK
from robodk.robomath import *  # Operacje macierzowe i matematyczne


def generate_stand(rdk, x, y, z, dx, dy, dz):
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    v = [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],  # dolna podstawa
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],  # górna podstawa
    ]

    triangles = \
        [v[0], v[2], v[1], v[0], v[3], v[2],    # Dół
         v[4], v[5], v[6], v[4], v[6], v[7],    # Góra
         v[0], v[1], v[5], v[0], v[5], v[4],    # Przód
         v[2], v[3], v[7], v[2], v[7], v[6],    # Tył
         v[0], v[4], v[7], v[0], v[7], v[3],    # Lewo
         v[1], v[2], v[6], v[1], v[6], v[5],    # Prawo
    ]

    points_mat = Mat(triangles).tr()
    stand_shape = rdk.AddShape(points_mat)
    stand_shape.setName("Podstawka_do_kostki")

    stand_shape.setPose(transl(x, y, z + 25.0))
    stand_shape.setColor([0.2, 0.2, 0.2, 1.0])

    return stand_shape


def generate_cube(rdk, size=50.0, x=0, y=0, z=0, rx=0, ry=0, rz=0):
    old_cube = rdk.Item('Kostka', ITEM_TYPE_FRAME)
    if old_cube.Valid():
        old_cube.Delete()

    rdk.Render(False)

    cube_frame = rdk.AddFrame('Kostka')
    start_pose = transl(x, y, z) * rotx(math.radians(rx)) * roty(math.radians(ry)) * rotz(math.radians(rz))
    cube_frame.setPose(start_pose)

    s = float(size) / 2.0
    v = [
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],  # Dół (-Z)
        [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]  # Góra (+Z)
    ]

    faces = [
        ([v[0], v[2], v[1], v[0], v[3], v[2]], 'Dół', [1.0, 1.0, 0.0, 1.0]),  # Żółty
        ([v[4], v[5], v[6], v[4], v[6], v[7]], 'Góra', [1.0, 1.0, 1.0, 1.0]),  # Biały
        ([v[0], v[1], v[5], v[0], v[5], v[4]], 'Tył', [0.0, 0.2, 1.0, 1.0]),  # Niebieski
        ([v[2], v[3], v[7], v[2], v[7], v[6]], 'Przód', [0.0, 0.8, 0.0, 1.0]),  # Zielony
        ([v[0], v[4], v[7], v[0], v[7], v[3]], 'Lewo', [1.0, 0.5, 0.0, 1.0]),  # Pomarańczowy
        ([v[1], v[2], v[6], v[1], v[6], v[5]], 'Prawo', [1.0, 0.0, 0.0, 1.0])  # Czerwony
    ]

    for triangles, name, color in faces:
        face_item = rdk.AddShape(triangles)
        face_item.setName(f'Sciana_{name}')

        face_item.setParent(cube_frame)
        face_item.setPose(transl(0, 0, 0))

        face_item.setColor(color)
        face_item.setVisible(True)

    rdk.Render(True)
    return cube_frame


def attach_cube(cube_frame, gripper):
    cube_frame.setParentStatic(gripper)


def detach_cube(rdk, cube_frame):
    station = rdk.Item('', ITEM_TYPE_STATION)
    cube_frame.setParentStatic(station)


def open_gripper_rdk(rdk, opening_mm=85.0):
    gripper_mech = rdk.Item('Chwytak_mech')
    if gripper_mech.Valid():
        gripper_mech.setJoints([float(opening_mm)])
        rdk.Render()


def close_gripper_rdk(rdk, closing_mm=56.0):
    gripper_mech = rdk.Item('Chwytak_mech')
    if gripper_mech.Valid():
        gripper_mech.setJoints([float(closing_mm)])
        rdk.Render()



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

    robodk_thread = threading.Thread(target=update_robodk_position, daemon=True)
    robodk_thread.start()

    # stand_1 = generate_stand(RDK, x=0, y=328, z=-10, dx=1000, dy=160, dz=30)
    # stand_2 = generate_stand(RDK, x=0, y=272, z=20, dx=1000, dy=50, dz=30)
    # stand_3 = generate_stand(RDK, x=0, y=384, z=20, dx=1000, dy=50, dz=30)
    # stand_4 = generate_stand(RDK, x=331, y=328, z=20, dx=338, dy=62, dz=30)
    # stand_5 = generate_stand(RDK, x=-200, y=328, z=20, dx=600, dy=62, dz=30)
    cube = generate_cube(RDK, size=56.0, x=-131, y=328, z=88)
    gripper = RDK.Item('Chwytak', ITEM_TYPE_FRAME)

    # attach_cube(cube, gripper)
    # detach_cube(RDK, cube)

    detach_cube(RDK, cube)
    moves_rtde.go_home()

    cube_away = True
    moves = "U"
    moves = moves.split()
    for mv in moves:
        robot_move(mv, cube_away)
        act_rad = moves_rtde.rtde_r.getActualQ()
        print(f"Wykonano ruch: {mv}. Aktualna pozycja robota: {act_rad}\n")


if __name__ == "__main__":
    main()


# Znane problemy:
# ---> Przy zbyt odległej kostce - detekcja problematyczna
# ---> Obraz z kamery nie powinien być obrócony o więcej niż 45 stopni
# ---> Problemy z ekstrapolacją przy 6 znalezionych kafelkach - problemy z identyfikacją minimów lokalnych
#       (przerwy między kafelkami)
# ---> grupowanie (klasteryzacja) kafelków - możliwe znalezienie zbyt małej liczby kafelków