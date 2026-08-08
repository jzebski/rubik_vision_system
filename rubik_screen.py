import numpy as np
import cv2
from rubik_tile import RubikTile
from wall_name import WallName
from typing import List


def convert_tile_loc(tile):
    if tile.wall_name == WallName.UP:
        x_start = 4
        y_start = 1
    elif tile.wall_name == WallName.FRONT:
        x_start = 4
        y_start = 4
    elif tile.wall_name == WallName.RIGHT:
        x_start = 7
        y_start = 4
    elif tile.wall_name == WallName.BACK:
        x_start = 10
        y_start = 4
    elif tile.wall_name == WallName.LEFT:
        x_start = 1
        y_start = 4
    elif tile.wall_name == WallName.DOWN:
        x_start = 4
        y_start = 7
    else:
        print("Błąd - niepoprawna nazwa ścianki")
        return

    tile_x = x_start + tile.wall_loc % 3
    tile_y = y_start + tile.wall_loc // 3
    return tile_x, tile_y


class RubikScreen:
    def __init__(self, tile_size):
        self.tile_size = tile_size
        self.width = 14 * tile_size
        self.height = 11 * tile_size
        self.screen = np.zeros((self.height, self.width, 3), dtype="uint8")

    def show(self):
        cv2.imshow("Kostka Rubika - widok siatki", self.screen)

    def draw_tile(self, tile):
        if self.tile_size != tile.size:
            print("Błąd - niezgodność rozmiarów kafelka")
            return
        elif not isinstance(tile, RubikTile):
            print("Błąd - niepoprawny typ kafelka")
            return
        else:
            ts = self.tile_size
            x_tile, y_tile = convert_tile_loc(tile)
            x_tile_0 = x_tile * ts
            y_tile_0 = y_tile * ts
            cv2.rectangle(self.screen, (x_tile_0, y_tile_0), (x_tile_0+ts, y_tile_0+ts), tile.color.value[::-1], -1)
            cv2.putText(self.screen, str(tile.wall_loc), (int(x_tile_0 + (1/3)*ts), int(y_tile_0 + (2/3)*ts)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 0, 0], 1)

    def draw_cube(self, cube):
        tl = cube.tiles_list
        ts = self.tile_size
        if (isinstance(tl, np.ndarray) and tl.shape == (6, 9)) or (isinstance(tl, List)):
            for wall in tl:
                for tile in wall:
                    self.draw_tile(tile)
        else:
            print("Błąd - kostka jest niekompletna")

        for i in range(13):
            if 4 <= i <= 7:
                cv2.line(self.screen, (i * ts, ts), (i * ts, self.height - ts), [0, 0, 0], 1)
            else:
                cv2.line(self.screen, (i * ts, 4 * ts), (i * ts, self.height - 4 * ts), [0, 0, 0], 1)

        for j in range(10):
            if 4 <= j <= 7:
                cv2.line(self.screen, (ts, j * ts), (self.width - ts, j * ts), [0, 0, 0], 1)
            else:
                cv2.line(self.screen, (4 * ts, j * ts), (self.width - 7 * ts, j * ts), [0, 0, 0], 1)

    def disp_moves_list(self, moves_str, move_num):
        moves_lst = moves_str.split(" ")
        i = 0
        for move in moves_lst:
            color = [0, 127, 127] if i == move_num else [255, 255, 255]
            cv2.putText(self.screen, move, (int((7.3 + i % 6) * self.tile_size),
                                            int(self.height - (3.3 - 0.9*(i//6)) * self.tile_size)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            i += 1