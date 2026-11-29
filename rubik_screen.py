import numpy as np
import cv2
from rubik_tile import RubikTile
from wall_name import WallName
from typing import List


# FUNKCJA do obliczenia pozycji kafelka na siatce 2D kostki
# WEJŚCIA:
#   -> tile: kafelek kostki (typ RubikTile)
# WYJŚCIA:
#   -> tile_x, tile_y: współrzędne x, y kafelka kostki w oknie z siatką 2D kostki
#
# Funkcja wymaga znajomości lokalizacji kafelka na danej ściance kostki oraz jego lokalizacji w obrębie tej ścianki.
# Na ich podstawie umożliwia przypisanie mu konkretnej komórki siatki 2D kostki.
# Siatka 2D kostki w wizualizacji 2D jest standardową siatką sześcianu podzieloną na 54 komórki (9 kafelków
# na ściankę * 6 ścianek). Siatka jest przypisana do prostokątnego okna wielkości 14 x 11 komórek w taki sposób, że
# komórki kafelków mają całkowite współrzędne. Wyznaczenie tych współrzędnych i ulokowanie kafelka jest zadaniem funkcji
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


# KLASA okna do wizualizacji 2D siatki kostki
# Atrybuty instancji:
#   -> self.tile_size: rozmiar kafelka (w wizualizacji 2D)
#   -> self.width: szerokość okna
#   -> self.height: wysokość okna
#   -> self.screen: właściwe okno - macierz pikseli np.array
class RubikScreen:
    def __init__(self, tile_size):
        self.tile_size = tile_size
        self.width = 14 * tile_size
        self.height = 11 * tile_size
        self.screen = 60 * np.ones((self.height, self.width, 3), dtype="uint8")     # Na starcie czarny ekran


    # METODA realizująca wyświetlenie okna
    def show(self):
        cv2.imshow("Kostka Rubika - widok siatki", self.screen)


    # METODA umożliwiająca narysowanie kafelka w oknie
    # WEJŚCIA:
    #   -> tile: kafelek kostki (typ RubikTile)
    def draw_tile(self, tile):
        if self.tile_size != tile.size:
            print("Błąd - niezgodność rozmiarów kafelka")
            return
        elif not isinstance(tile, RubikTile):
            print("Błąd - niepoprawny typ kafelka")
            return
        else:
            ts = self.tile_size
            x_tile, y_tile = convert_tile_loc(tile)     # Wyznaczenie położenia kafelka w oknie na podstawie jego
                                                        # właściwości
            x_tile_0 = x_tile * ts
            y_tile_0 = y_tile * ts
            # Narysowanie kafelka jako kwadratu o określonej barwie oraz umieszczenie w nim cyfry umożliwiającej
            # identyfikację jego położenia w obrębie ścianki kostki
            cv2.rectangle(self.screen, (x_tile_0, y_tile_0), (x_tile_0+ts, y_tile_0+ts), tile.color.value[::-1], -1)
            cv2.putText(self.screen, str(tile.wall_loc), (int(x_tile_0 + (1/3)*ts), int(y_tile_0 + (2/3)*ts)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 0, 0], 1)


    # METODA umożliwiająca narysowanie siatki całej kostki w oknie
    # WEJŚCIA:
    #   -> cube: kostka Rubika (typ RubikCube)
    def draw_cube(self, cube):
        tl = cube.tiles_list
        ts = self.tile_size
        if (isinstance(tl, np.ndarray) and tl.shape == (6, 9)) or (isinstance(tl, List)):
            for wall in tl:
                for tile in wall:
                    self.draw_tile(tile)
        else:
            print("Błąd - kostka jest niekompletna")

        # Narysowanie linii pionowych siatki okna 2D (w tym konturów kafelków dla lepszej widoczności siatki kostki)
        for i in range(14):
            th = 1 + 2 * int(i in [1, 4, 7, 10, 13])
            if 4 <= i <= 7:
                cv2.line(self.screen, (i * ts, ts), (i * ts, self.height - ts), [0, 0, 0], th)
            else:
                cv2.line(self.screen, (i * ts, 4 * ts), (i * ts, self.height - 4 * ts), [0, 0, 0], th)

        # Narysowanie linii poziomych siatki okna 2D (w tym konturów kafelków dla lepszej widoczności siatki kostki)
        for j in range(11):
            th = 1 + 2 * int(j in [1, 4, 7, 10])
            if 4 <= j <= 7:
                cv2.line(self.screen, (ts, j * ts), (self.width - ts, j * ts), [0, 0, 0], th)
            else:
                cv2.line(self.screen, (4 * ts, j * ts), (self.width - 7 * ts, j * ts), [0, 0, 0], th)


    # METODA umożliwiająca wyświetlenie listy wykonywanych ruchów (w notacji Kociemby) do animacji wyglądu kostki
    # na siatce 2D
    # WEJŚCIA:
    #   -> moves_str: lista ruchów w postaci stringa (wedle notacji Kociemby)
    #   -> move_num: numer na liście moves_str odpowiadający aktualnie wykonywanemu ruchowi
    def disp_moves_list(self, moves_str, move_num):
        moves_lst = moves_str.split(" ")
        i = 0
        for move in moves_lst:
            # Oznaczenie literowe aktualnie wykonywanego ruchu jest podświetlone na inny kolor
            color = [0, 127, 127] if i == move_num else [255, 255, 255]
            cv2.putText(self.screen, move, (int((7.3 + i % 6) * self.tile_size),
                                            int(self.height - (3.3 - 0.9*(i//6)) * self.tile_size)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            i += 1