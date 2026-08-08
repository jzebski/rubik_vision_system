import numpy as np
from wall_name import WallName


class RubikCube:
    def __init__(self, tiles_list: np.array):
        self.tiles_list = tiles_list
        # każdy wiersz -> inna ścianka

    def change_tile_loc(self, tile, wall, loc):
        tile.change_loc(wall, loc)
        tile_buff = self.tiles_list[wall, loc]
        self.tiles_list[wall, loc] = tile
        return tile_buff

    def move_clkwise(self, wall):
        tile_buff1 = self.change_tile_loc(self.tiles_list[wall, 0], wall, 2)
        tile_buff2 = self.change_tile_loc(self.tiles_list[wall, 1], wall, 5)
        tile_buff1 = self.change_tile_loc(tile_buff1, wall, 8)
        tile_buff2 = self.change_tile_loc(tile_buff2, wall, 7)
        tile_buff1 = self.change_tile_loc(tile_buff1, wall, 6)
        tile_buff2 = self.change_tile_loc(tile_buff2, wall, 3)
        _ = self.change_tile_loc(tile_buff1, wall, 0)
        _ = self.change_tile_loc(tile_buff2, wall, 1)

        old_walls = None
        tile_locs = None
        if wall == 0:
            old_walls = [WallName.FRONT, WallName.LEFT, WallName.BACK, WallName.RIGHT]
            tile_locs = [[0, 1, 2]] * 4
        elif wall == 1:
            old_walls = [WallName.UP, WallName.RIGHT, WallName.DOWN, WallName.LEFT]
            tile_locs = [[6, 7, 8], [0, 3, 6], [2, 1, 0], [8, 5, 2]]
        elif wall == 2:
            old_walls = [WallName.UP, WallName.BACK, WallName.DOWN, WallName.FRONT]
            tile_locs = [[8, 5, 2], [0, 3, 6], [8, 5, 2], [8, 5, 2]]
        elif wall == 3:
            old_walls = [WallName.UP, WallName.LEFT, WallName.DOWN, WallName.RIGHT]
            tile_locs = [[2, 1, 0], [0, 3, 6], [6, 7, 8], [8, 5, 2]]
        elif wall == 4:
            old_walls = [WallName.UP, WallName.FRONT, WallName.DOWN, WallName.BACK]
            tile_locs = [[0, 3, 6], [0, 3, 6], [0, 3, 6], [8, 5, 2]]
        elif wall == 5:
            old_walls = [WallName.FRONT, WallName.RIGHT, WallName.BACK, WallName.LEFT]
            tile_locs = [[6, 7, 8]] * 4

        new_walls = old_walls[1:]
        new_walls.extend([old_walls[0]])

        tile_buff = [0, 0, 0]
        for i in range(4):
            for j in range(3):
                if i == 0:
                    tile_buff[j] = self.change_tile_loc(self.tiles_list[old_walls[i], tile_locs[i][j]], new_walls[i], tile_locs[(i+1)%4][j])
                else:
                    tile_buff[j] = self.change_tile_loc(tile_buff[j], new_walls[i], tile_locs[(i+1)%4][j])

    def move_counterclkwise(self, wall):
        tile_buff1 = self.change_tile_loc(self.tiles_list[wall, 0], wall, 6)
        tile_buff2 = self.change_tile_loc(self.tiles_list[wall, 1], wall, 3)
        tile_buff1 = self.change_tile_loc(tile_buff1, wall, 8)
        tile_buff2 = self.change_tile_loc(tile_buff2, wall, 7)
        tile_buff1 = self.change_tile_loc(tile_buff1, wall, 2)
        tile_buff2 = self.change_tile_loc(tile_buff2, wall, 5)
        _ = self.change_tile_loc(tile_buff1, wall, 0)
        _ = self.change_tile_loc(tile_buff2, wall, 1)

        old_walls = None
        tile_locs = None
        if wall == 0:
            old_walls = [WallName.BACK, WallName.LEFT, WallName.FRONT, WallName.RIGHT]
            tile_locs = [[0, 1, 2]] * 4
        elif wall == 1:
            old_walls = [WallName.UP, WallName.LEFT, WallName.DOWN, WallName.RIGHT]
            tile_locs = [[6, 7, 8], [8, 5, 2], [2, 1, 0], [0, 3, 6]]
        elif wall == 2:
            old_walls = [WallName.UP, WallName.FRONT, WallName.DOWN, WallName.BACK]
            tile_locs = [[8, 5, 2], [8, 5, 2], [8, 5, 2], [0, 3, 6]]
        elif wall == 3:
            old_walls = [WallName.UP, WallName.RIGHT, WallName.DOWN, WallName.LEFT]
            tile_locs = [[0, 1, 2], [2, 5, 8], [8, 7, 6], [6, 3, 0]]
        elif wall == 4:
            old_walls = [WallName.UP, WallName.BACK, WallName.DOWN, WallName.FRONT]
            tile_locs = [[0, 3, 6], [8, 5, 2], [0, 3, 6], [0, 3, 6]]
        elif wall == 5:
            old_walls = [WallName.FRONT, WallName.LEFT, WallName.BACK, WallName.RIGHT]
            tile_locs = [[6, 7, 8]] * 4

        new_walls = old_walls[1:]
        new_walls.extend([old_walls[0]])

        tile_buff = [0, 0, 0]
        for i in range(4):
            for j in range(3):
                if i == 0:
                    tile_buff[j] = self.change_tile_loc(self.tiles_list[old_walls[i], tile_locs[i][j]], new_walls[i], tile_locs[(i+1)%4][j])
                else:
                    tile_buff[j] = self.change_tile_loc(tile_buff[j], new_walls[i], tile_locs[(i+1)%4][j])

    def move(self, move_str):
        if move_str == "U":
            self.move_clkwise(WallName.UP)
        elif move_str == "U'":
            self.move_counterclkwise(WallName.UP)
        elif move_str == "U2":
            self.move_clkwise(WallName.UP)
            self.move_clkwise(WallName.UP)
        elif move_str == "F":
            self.move_clkwise(WallName.FRONT)
        elif move_str == "F'":
            self.move_counterclkwise(WallName.FRONT)
        elif move_str == "F2":
            self.move_clkwise(WallName.FRONT)
            self.move_clkwise(WallName.FRONT)
        elif move_str == "R":
            self.move_clkwise(WallName.RIGHT)
        elif move_str == "R'":
            self.move_counterclkwise(WallName.RIGHT)
        elif move_str == "R2":
            self.move_clkwise(WallName.RIGHT)
            self.move_clkwise(WallName.RIGHT)
        elif move_str == "B":
            self.move_clkwise(WallName.BACK)
        elif move_str == "B'":
            self.move_counterclkwise(WallName.BACK)
        elif move_str == "B2":
            self.move_clkwise(WallName.BACK)
            self.move_clkwise(WallName.BACK)
        elif move_str == "L":
            self.move_clkwise(WallName.LEFT)
        elif move_str == "L'":
            self.move_counterclkwise(WallName.LEFT)
        elif move_str == "L2":
            self.move_clkwise(WallName.LEFT)
            self.move_clkwise(WallName.LEFT)
        elif move_str == "D":
            self.move_clkwise(WallName.DOWN)
        elif move_str == "D'":
            self.move_counterclkwise(WallName.DOWN)
        elif move_str == "D2":
            self.move_clkwise(WallName.DOWN)
            self.move_clkwise(WallName.DOWN)
        else:
            print("Błąd - niepoprawna nazwa ruchu")