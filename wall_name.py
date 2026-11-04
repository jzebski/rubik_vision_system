from enum import Enum

# Typ wyliczeniowy - ścianka kostki
# Umożliwia powiązanie każdej ścianki kostki z etykietą liczbową
# Kolejność odpowiada m.in. kolejności podawania ścianek w notacji Kociemby
class WallName:
    UP = 0
    FRONT = 1
    RIGHT = 2
    BACK = 3
    LEFT = 4
    DOWN = 5
