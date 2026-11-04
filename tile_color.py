from enum import Enum

# Typ wyliczeniowy - kolor kafelka:
# Zawiera każdą z 6 standardowych barw kostki
# Każdej barwie przypisana jest odpowiadające jej typowa wartość RGB, użyta następnie w wizualizacji 2D
class TileColor(Enum):
    WHITE = [255, 255, 255]
    GREEN = [0, 210, 70]
    RED = [255, 0, 0]
    BLUE = [0, 0, 255]
    ORANGE = [255, 180, 0]
    YELLOW = [255, 255, 0]