from pathlib import Path
import shutil

import os
import json
import time

import numpy as np

from rubik_vision_2 import detect_wall_fs, roi_dict
from tile_color import TileColor


# Zbiór wszystkich katalogów, z których pobierane są próbki zdjęć
paths_list = ["./cam_images"]


# Lokalizacja docelowa zapisu zdjęć
out_dir = Path("./all_photos")


# --------- Przygotowanie zdjęć do testów (skopiowanie do jednego katalogu) ---------
def prepare_all_imgs(paths_list, output_dir, offset=0):
    ext = {".jpg", ".jpeg", ".png"}
    output_dir.mkdir(parents=True, exist_ok=True)
    img_paths = []
    for path in paths_list:
        path = Path(path)
        img_paths.extend([p for p in path.iterdir() if p.is_file() and p.suffix in ext])

    for idx, path in enumerate(img_paths):
        out = output_dir/f"{idx + offset}.jpg"
        shutil.copy2(path, out)


# Słownik poprawnych kolorów - dane treningowe
# Klucz - numer zdjęcia w katalogu
# Wartość - lista poprawnych barw ścianki kostki ze zdjęcia ułożónych w kolejności wierszowej
correct_tile_colors_train = {0: [TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.RED],
                       1: [TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED],
                       2: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
                       3: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
                       4: [TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW],
                       5: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.RED],
                       6: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE],
                       7: [TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.GREEN],
                       8: [TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.GREEN],
                       10: [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.ORANGE],
                       12: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
                       13: [TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.BLUE],
                       14: [TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.GREEN],
                       15: [TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.RED],
                       18: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN],
                       20: [TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                       21: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.RED],
                       23: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE],
                       27: [TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE],
                       28: [TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.GREEN],
                       34: [TileColor.GREEN, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW],
                       35: [TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW],
                       36: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED],
                       37: [TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.YELLOW],
                       39: [TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE],
                       41: [TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE],
                       43: [TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
                       47: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN],
                       49: [TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                       51: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.GREEN],
                       54: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE],
                       56: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
                       58: [TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
                       60: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE],
                       61: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.BLUE],
                       65: [TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN],
                       66: [TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE],
                       67: [TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE, TileColor.RED],
                       72: [TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE],
                       73: [TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE ,TileColor.RED],
                       74: [TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
                       77: [TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE],
                       78: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN],
                       79: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
                       80: [TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN],
                       82: [TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.BLUE],
                       86: [TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
                       90: [TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN],
                       93: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE],
                       104: [TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                       107: [TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.RED],
                       108: [TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE],
                       116: [TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED],
                       120: [TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE],
                       127: [TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE],
                       129: [TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE],
                       130: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
                       134: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
                       136: [TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE],
                       137: [TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN],
                       138: [TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED],
                       140: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE],
                       141: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED],
                       143: [TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE],
                       144: [TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
                       145: [TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
                       146: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED],
                       147: [TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE],
                       148: [TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE],
                       150: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED],
                       151: [TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE],
                       153: [TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                       155: [TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE],
                       158: [TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.GREEN],
                       159: [TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
                       160: [TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN],
                       161: [TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
                       162: [TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN],
                       164: [TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.GREEN],
                       166: [TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED],
                       168: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE],
                       171: [TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN],
                       174: [TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE],
                       175: [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.RED],
                       179: [TileColor.WHITE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN],
                       181: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN],
                       188: [TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE],
                       189: [TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN],
                       192: [TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE],
                       194: [TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.BLUE],
                       195: [TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW],
                       196: [TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE],
                       198: [TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE],
                       201: [TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.BLUE],
                       204: [TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.WHITE],
                       206: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.YELLOW],
                       207: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
                       212: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.YELLOW],
                       214: [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
                       216: [TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.BLUE],
                       217: [TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE],
                       218: [TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE],
                       219: [TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE],
                       220: [TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE],
                       224: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
                       225: [TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE],
                       226: [TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE],
                       229: [TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.WHITE],
                       230: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.RED],
                       232: [TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE],
                       233: [TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.BLUE],
                       234: [TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE],
                       235: [TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN],
                       242: [TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.GREEN],
                       244: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
                       246: [TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
                       249: [TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN],
                       250: [TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED],
                       253: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW],
                       254: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW],
                       255: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN],
                       257: [TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.GREEN],
                       258: [TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
                       259: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
                       261: [TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
                       262: [TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN],
                       263: [TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE],
                       264: [TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW],
                       265: [TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE],
                       266: [TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
                       267: [TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW],
                       268: [TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE],
                       269: [TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.RED],
                       270: [TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
                       271: [TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED],
                       272: [TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE],
                       273: [TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE],
                       274: [TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE],
                       275: [TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW],
                       276: [TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW],
                       277: [TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE],
                       278: [TileColor.ORANGE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE],
                       279: [TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE],
                       280: [TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE],
                       281: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN],
                       282: [TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE],
                       283: [TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW]
                            }


correct_tile_colors_test = {9: [TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE],
                            11: [TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.GREEN],
                            16: [TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE],
                            17: [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE],
                            19: [TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.GREEN],
                            22: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED],
                            26: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW],
                            30: [TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW],
                            31: [TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE],
                            40: [TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED],
                            44: [TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW],
                            47: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN],
                            57: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
                            64: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
                            69: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE],
                            70: [TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.RED],
                            83: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
                            89: [TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.RED],
                            91: [TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW],
                            94: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE],
                            97: [TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.GREEN],
                            100: [TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE],
                            103: [TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE],
                            107: [TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.RED],
                            111: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN],
                            126: [TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE],
                            127: [TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE],
                            129: [TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE],
                            133: [TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW],
                            139: [TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.BLUE],
                            142: [TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE],
                            149: [TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.BLUE],
                            152: [TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW],
                            154: [TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW],
                            156: [TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE],
                            157: [TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE],
                            163: [TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED],
                            165: [TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE],
                            167: [TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.RED, TileColor.BLUE],
                            169: [TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE],
                            170: [TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE],
                            172: [TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE],
                            173: [TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE],
                            176: [TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.RED],
                            177: [TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE],
                            178: [TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW],
                            180: [TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW],
                            182: [TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED],
                            183: [TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.RED],
                            187: [TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN],
                            190: [TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.RED],
                            197: [TileColor.ORANGE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE],
                            199: [TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE],
                            202: [TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW],
                            203: [TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE],
                            205: [TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.ORANGE],
                            210: [TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.WHITE],
                            215: [TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN],
                            221: [TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN],
                            222: [TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED],
                            223: [TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE],
                            227: [TileColor.WHITE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW],
                            228: [TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE],
                            231: [TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW],
                            236: [TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.BLUE],
                            237: [TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE],
                            239: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW],
                            240: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN],
                            241: [TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN],
                            243: [TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
                            245: [TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE],
                            248: [TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE],
                            259: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
                            267: [TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE],
                            268: [TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE],
                            284: [TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE],
                            285: [TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE],
                            286: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.YELLOW],
                            287: [TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
                            288: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.GREEN],
                            289: [TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.ORANGE],
                            290: [TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW],
                            291: [TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.WHITE],
                            292: [TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED],
                            293: [TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE],
                            294: [TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.WHITE],
                            295: [TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE],
                            296: [TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN],
                            297: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.RED],
                            298: [TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE],
                            299: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE],
                            300: [TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.RED],
                            301: [TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.GREEN],
                            303: [TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
                            304: [TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE],
                            305: [TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE],
                            306: [TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.GREEN],
                            307: [TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE],
                            308: [TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.RED],
                            310: [TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE],
                            311: [TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED],
                            312: [TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.WHITE],
                            313: [TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW],
                            314: [TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE],
                            315: [TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
                            316: [TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE],
                            317: [TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.WHITE],
                            319: [TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE],
                            320: [TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE],
                            321: [TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.BLUE],
                            322: [TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED],
                            325: [TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE],
                            326: [TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN],
                            327: [TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW],
                            328: [TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
                            331: [TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.BLUE],
                            334: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.WHITE],
                            336: [TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE],
                            337: [TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.WHITE],
                            338: [TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN],
                            341: [TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
                            343: [TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.BLUE],
                            345: [TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE],
                            346: [TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE],
                            348: [TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.ORANGE],
                            351: [TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE],
                            352: [TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE],
                            353: [TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE],
                            354: [TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
                            357: [TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE],
                            358: [TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
                            359: [TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.ORANGE],
                            361: [TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE],
                            363: [TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.WHITE],
                            365: [TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE],
                            366: [TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED],
                            367: [TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED],
                            368: [TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN],
                            369: [TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN],
                            371: [TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW],
                            372: [TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE],
                            374: [TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.RED],
                            377: [TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW],
                            378: [TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.WHITE],
                            379: [TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE],
                            381: [TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.GREEN],
                            384: [TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
                            385: [TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.ORANGE],
                            389: [TileColor.BLUE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE],
                            390: [TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.RED],
                            394: [TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.BLUE],
                            395: [TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN],
                            396: [TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW],
                            397: [TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
                            398: [TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN],
                            400: [TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
                            402: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE],
                            405: [TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.RED],
                            406: [TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN],
                            409: [TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.GREEN],
                            410: [TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN],
                            411: [TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE],
                            412: [TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE],
                            413: [TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN],
                            414: [TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE],
                            415: [TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.WHITE],
                            416: [TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
                            417: [TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW],
                            418: [TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED],
                            419: [TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE],
                            420: [TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN],
                            421: [TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                            422: [TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.ORANGE],
                            423: [TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.WHITE],
                            424: [TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE],
                            425: [TileColor.BLUE, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.RED],
                            426: [TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW],
                            427: [TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.GREEN],
                            428: [TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW],
                            429: [TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE],
                            430: [TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN],
                            431: [TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.WHITE],
                            432: [TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE],
                            433: [TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.RED],
                            434: [TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.YELLOW],
                            435: [TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN],
                            436: [TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.RED],
                            437: [TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN],
                            438: [TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW],
                            439: [TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN],
                            440: [TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN],
                            441: [TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE],
                            442: [TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
                            443: [TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.WHITE],
                            444: [TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW],
                            445: [TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW],
                            446: [TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE],
                            447: [TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE],
                            448: [TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE],
                            449: [TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE],
                            450: [TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED],
                            451: [TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE],
                            452: [TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE],
                            453: [TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.RED],
                            454: [TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW],
                            455: [TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED],
                            456: [TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE],
                            457: [TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW],
                            458: [TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE],
                            459: [TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                            460: [TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW],
                            461: [TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.WHITE],
                            462: [TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE],
                            463: [TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE],
                            464: [TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.RED],
                            465: [TileColor.BLUE, TileColor.BLUE, TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW],
                            466: [TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW],
                            467: [TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE],
                            468: [TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN],
                            469: [TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE],
                            470: [TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.WHITE],
                            471: [TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.BLUE],
                            472: [TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE],
                            473: [TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.ORANGE],
                            474: [TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE],
                            475: [TileColor.WHITE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.YELLOW],
                            476: [TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE],
                            477: [TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.GREEN, TileColor.RED],
                            478: [TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.WHITE],
                            479: [TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW],
                            480: [TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE],
                            481: [TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.ORANGE],
                            482: [TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW],
                            483: [TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE],
                            484: [TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE],
                            485: [TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE],
                            486: [TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN],
                            487: [TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN],
                            488: [TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED],
                            489: [TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.RED],
                            }


# Słownik poprawnych kolorów - dane testowe
# Klucz - numer zdjęcia w katalogu
# Wartość - lista poprawnych barw ścianki kostki ze zdjęcia ułożónych w kolejności wierszowej
# correct_tile_colors_test = {0: [TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.RED],
#                        1: [TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED],
#                        2: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
#                        3: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
#                        4: [TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW],
#                        5: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.RED],
#                        6: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE],
#                        7: [TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.GREEN],
#                        8: [TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.GREEN],
#                        10: [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.ORANGE],
#                        12: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
#                        13: [TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.BLUE],
#                        14: [TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.GREEN],
#                        15: [TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.RED],
#                        18: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN],
#                        20: [TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
#                        21: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.RED],
#                        23: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE],
#                        27: [TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE],
#                        28: [TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.GREEN],
#                        34: [TileColor.GREEN, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW],
#                        35: [TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW],
#                        36: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED],
#                        37: [TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.YELLOW],
#                        39: [TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE],
#                        41: [TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE],
#                        43: [TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
#                        47: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN],
#                        49: [TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
#                        51: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.GREEN],
#                        54: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE],
#                        56: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
#                        58: [TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
#                        60: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE],
#                        61: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.BLUE],
#                        65: [TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN],
#                        66: [TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE],
#                        67: [TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE, TileColor.RED],
#                        72: [TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE],
#                        73: [TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE ,TileColor.RED],
#                        74: [TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
#                        77: [TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE],
#                        78: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN],
#                        79: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
#                        80: [TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN],
#                        82: [TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.BLUE],
#                        86: [TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
#                        90: [TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN],
#                        93: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE],
#                        104: [TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
#                        107: [TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.RED],
#                        108: [TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE],
#                        116: [TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED],
#                        120: [TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE],
#                        127: [TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE],
#                        129: [TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE],
#                        130: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
#                        134: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
#                        136: [TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE],
#                        137: [TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN],
#                        138: [TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED],
#                        140: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE],
#                        141: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED],
#                        143: [TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE],
#                        144: [TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
#                        145: [TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
#                        146: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED],
#                        147: [TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE],
#                        148: [TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE],
#                        150: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED],
#                        151: [TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE],
#                        153: [TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
#                        155: [TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE],
#                        158: [TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.GREEN],
#                        159: [TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
#                        160: [TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN],
#                        161: [TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
#                        162: [TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN],
#                        164: [TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.GREEN],
#                        166: [TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED],
#                        168: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE],
#                        171: [TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN],
#                        174: [TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE],
#                        175: [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.RED],
#                        179: [TileColor.WHITE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN],
#                        181: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN],
#                        188: [TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE],
#                        189: [TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN],
#                        192: [TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE],
#                        194: [TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.BLUE],
#                        195: [TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW],
#                        196: [TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE],
#                        198: [TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE],
#                        201: [TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.BLUE],
#                        204: [TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.WHITE],
#                        206: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.YELLOW],
#                        207: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
#                        212: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.YELLOW],
#                        214: [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
#                        216: [TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.BLUE],
#                        217: [TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE],
#                        218: [TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE],
#                        219: [TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE],
#                        220: [TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE],
#                        224: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
#                        225: [TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE],
#                        226: [TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE],
#                        229: [TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.WHITE],
#                        230: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.RED],
#                        232: [TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE],
#                        233: [TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.BLUE],
#                        234: [TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE],
#                        235: [TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN],
#                        241: [TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN],
#                        242: [TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.GREEN],
#                        244: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
#                        246: [TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
#                        249: [TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN],
#                        250: [TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED],
#                        253: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW],
#                        254: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW],
#                        255: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN],
#                        257: [TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.GREEN],
#                        258: [TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
#                        259: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
#                        261: [TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
#                        262: [TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN],
#                        263: [TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE],
#                        264: [TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW],
#                        265: [TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE],
#                        266: [TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE],
#                        267: [TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW],
#                        268: [TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE],
#                        269: [TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.RED],
#                        270: [TileColor.WHITE, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
#                        271: [TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED],
#                        272: [TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE],
#                        273: [TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE],
#                        274: [TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE],
#                        275: [TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.YELLOW],
#                        276: [TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW],
#                        277: [TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE],
#                        278: [TileColor.ORANGE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE],
#                        279: [TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE],
#                        280: [TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE],
#                        281: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN],
#                        282: [TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE],
#                        283: [TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.YELLOW],
#                        284: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.GREEN],
#                        285: [TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE],
#                        286: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.RED, TileColor.YELLOW],
#                        287: [TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
#                        288: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.GREEN],
#                        289: [TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
#                        290: [TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW],
#                        291: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.GREEN],
#                        292: [TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.RED],
#                        293: [TileColor.RED, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE],
#                        294: [TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.WHITE],
#                        295: [TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE],
#                        296: [TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN],
#                        297: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.RED],
#                        298: [TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE],
#                        299: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE],
#                        300: [TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.RED],
#                        301: [TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.GREEN],
#                        302: [TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE],
#                        303: [TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
#                        304: [TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE],
#                        305: [TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE],
#                        306: [TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.GREEN],
#                        307: [TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE],
#                        308: [TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE],
#                        309: [TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE],
#                        310: [TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE],
#                        311: [TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED],
#                        312: [TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.WHITE],
#                        313: [TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW],
#                        314: [TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE],
#                        315: [TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
#                        316: [TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE],
#                        317: [TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.WHITE],
#                        318: [TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE],
#                        319: [TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE],
#                        320: [TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.BLUE, TileColor.BLUE]
#                             }

# Powiązanie typu wyliczeniowego TileColor z oznaczeniem literowym
tile_colors_strings = {TileColor.WHITE: 'W', TileColor.GREEN: 'G', TileColor.RED: 'R', TileColor.BLUE: 'B',
                       TileColor.ORANGE: 'O', TileColor.YELLOW: 'Y'}


# FUNKCJA do automatycznego przygotowania danych treningowych modelu KNN detekcji barw lub wykonania testów poprawności
# działania systemu wizyjnego na zbiorze zdjęć testowych
# WEJŚCIA:
#   -> dir: katalog z któego pobierane są zdjęcia treningowe/testowe
#   -> prepare_data_for_train: wartość True -> funkcja realizuje przygotowanie zbioru danych treningowych;
#                              wartość False -> funkcja wykonuje zbiór testów na zdjęciach testowych
def test_all_imgs(dir, prepare_data_for_train=False):
    path = Path("./" + dir)
    imgs_num = sum(1 for p in path.iterdir() if p.is_file())
    all_imgs_idx = np.arange(imgs_num)
    all_imgs_train_idx = np.array(list(correct_tile_colors_train.keys()))
    all_imgs_test_idx = np.array(list(correct_tile_colors_test.keys()))
    times_list = []

    tests_passed = 0
    if prepare_data_for_train:          # Jeżeli True -> przygotowanie danych treningowych; False -> testy
        imgs_used = correct_tile_colors_train
    else:
        imgs_used = correct_tile_colors_test

    for i, correct in imgs_used.items():
        if i in roi_dict.keys():
            roi = roi_dict[i]
        else:
            keys = np.array([k for k, v in roi_dict.items()])
            keys_lower = keys[keys < i]
            roi = roi_dict[keys_lower[-1]]                  # przygotowanie ROI dla każdego klucza (obrazu w zbiorze)

        img_path = dir + "/" + str(i) + ".jpg"
        correct_str = [tile_colors_strings[i] for i in correct]

        if prepare_data_for_train:
            train_file = 'color_data.json'                                        # plik zapisu danych treningowych
            hsv_means = detect_wall_fs(img_path, roi=roi, return_hsv_values=True, read_params_from_file=True) # wywołanie funkcji systemu wizyjnego
            # print(f"Obraz nr {i}")
            if os.path.getsize(train_file) > 0:
                with open(train_file, 'r') as f:            # odczyt starych danych z pliku
                    data = json.load(f)
            else:
                data = {'X_tr': [], 'y_tr': []}

            if i == 0:
                data = {'X_tr': [], 'y_tr': []}             # przy każdym uruchomieniu dane treningowe są pobierane od nowa

            data['X_tr'].extend(hsv_means)                  # przygotowanie słownika, gdzie X_tr przechowuje zbiór wartośći HSV
            data['y_tr'].extend(correct_str)                # a zbiór y_tr właściwe etykiety

            with open(train_file, 'w') as f:
                json.dump(data, f)

        else:
            try:
                time_before = time.time()
                tile_colors = detect_wall_fs(img_path, roi=roi, read_params_from_file=True)
                time_after = time.time()
                times_list.append(time_after - time_before)
                if tile_colors == correct:
                    tests_passed += 1
                    # print("SUKCES !\n")
                else:
                    pass
                    # print("Błąd - niepoprawne kolory \n")
            except Exception as e:
                pass
                # print(f"Obraz nr {i}: - błąd: ", e)

            if i == max(all_imgs_test_idx):
                tests_num = max(all_imgs_test_idx.shape)    # liczba wszystkich testów
                print(f"Liczba testów zakończonych sukcesem: {tests_passed}/{tests_num}")
                acc = (tests_passed/tests_num) * 100
                print(f"Dokładność systemu wizyjnego (na zbiorze testowym): {acc:.3f}")
                print(f"\nCzasy identyfikacji układu kolorów dla kolejnych obrazów testowych: ", times_list)

    return times_list


# # ------- Przygotowanie wszystkich obrazków testowych (skopiowanie do jednego folderu i numeracja) -------
# prepare_all_imgs(paths_list, out_dir)
# prepare_all_imgs(["./cam_images_4"], out_dir, offset=413)

# # ------- Zapisanie poprawnych wartości do treningu do pliku .json -------

n_tests = 5
# Liczba obrazów testowych: 240

times_lst_all = []
for i in range(n_tests):
    times_lst = test_all_imgs("all_photos", prepare_data_for_train=False)

    times_lst_sum = sum(times_lst)
    print(f"\n\nCałkowity czas trwania testu nr {i+1} dla wszystkich obrazów: ", times_lst_sum)
    times_lst_all.extend(times_lst)

times_arr_all = np.array(times_lst_all)

print("Całkowita liczba obrazów testowych: ", int(len(times_lst_all)/n_tests))
print("\nŚredni czas skanowania pojedynczej ścianki: ", np.mean(times_arr_all))
print("\nOdchylenie standardowe czasu skanowania pojedynczej ścianki: ", np.std(times_arr_all))


# # ------- Weryfikacja poprawności utworzonych danych treningowych -------
# with open('color_data.json', 'r') as f:
#     color_data = json.load(f)
#
# xtr = color_data['X_tr']
# ytr = color_data['y_tr']
#
# for i in range(len(xtr)):
#     keys = list(correct_tile_colors_train.keys())
#     print(keys[i//9], "-> ", xtr[i], ": ", ytr[i])

