class RubikTile:
    def __init__(self, color, wall_name, wall_loc, size=50):
        self.size = size
        self.color = color
        self.wall_name = wall_name
        self.wall_loc = wall_loc

    def change_loc(self, new_wall, new_loc):
        self.wall_name = new_wall
        self.wall_loc = new_loc

