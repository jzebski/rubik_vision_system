# KLASA kafelka kostki
# Atrybuty instancji:
#   -> self.size: rozmiar kafelka (w wizualizacji 2D)
#   -> self.color: kolor kafelka (typ TileColor)
#   -> self.wall_name: nazwa ścianki, na której znajduje się kafelek (typ WallName)
#   -> self.wall_loc: lokalizacja kafelka w obrębie ścianki kostki (0-8)
class RubikTile:
    def __init__(self, color, wall_name, wall_loc, size=50):
        self.size = size
        self.color = color
        self.wall_name = wall_name
        self.wall_loc = wall_loc

    # METODA umożliwiająca zmianę położenia kafelka na kostce (do wizualizacji 2D)
    # WEJŚCIA:
    #   -> new_wall: ścianka docelowego położenia kafelka (typ WallName)
    #   -> new_loc: docelowa lokalizacja kafelka kostki na ściance (0-8)
    def change_loc(self, new_wall, new_loc):
        self.wall_name = new_wall
        self.wall_loc = new_loc

