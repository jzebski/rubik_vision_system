from pathlib import Path
import shutil

import os
import json

import numpy as np

from rubik_vision_2 import detect_wall_fs, roi_dict
from tile_color import TileColor

# --------- Przygotowanie zdjęć do testów (skopiowanie od jednego katalogu) ---------
paths_list = ["./cam_images", "./photos/1", "./photos/2", "./photos/3", "./photos/4", "./photos/5", "./photos/6",
              "./photos/7", "./photos/8", "./photos/9", "./photos/10", "./photos/11", "./photos/12", "./photos/13",
              "./photos/additional"]

out_dir = Path("./all_photos")


def prepare_all_imgs(paths_list, output_dir):
    ext = {".jpg", ".jpeg", ".png"}
    output_dir.mkdir(parents=True, exist_ok=True)
    img_paths = []
    for path in paths_list:
        path = Path(path)
        img_paths.extend([p for p in path.iterdir() if p.is_file() and p.suffix in ext])

    for idx, path in enumerate(img_paths):
        out = output_dir/f"{idx}.jpg"
        shutil.copy2(path, out)


correct_tile_colors = [[TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE], # 0
                       [TileColor.BLUE, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],        # 1
                      ]# [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.ORANGE],      # 2
                      #  [TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.BLUE]           # 3
                      # ]



tile_colors_strings = {TileColor.WHITE: 'W', TileColor.GREEN: 'G', TileColor.RED: 'R', TileColor.BLUE: 'B',
                       TileColor.ORANGE: 'O', TileColor.YELLOW: 'Y'}


def test_all_imgs(dir, prepare_data_for_train=False):
    path = Path("./" + dir)
    imgs_num = sum(1 for p in path.iterdir() if p.is_file())
    for i in range(2):
        if i in roi_dict.keys():
            roi = roi_dict[i]
        else:
            keys = np.array([k for k, v in roi_dict.items()])
            keys_lower = keys[keys < i]
            roi = roi_dict[keys_lower[-1]]

        img_path = dir + "/" + str(i) + ".jpg"
        correct = correct_tile_colors[i]
        correct_str = [tile_colors_strings[i] for i in correct]
        tile_colors = detect_wall_fs(img_path, roi=roi)

        if prepare_data_for_train:
            train_file = 'color_data.json'
            hsv_means = detect_wall_fs(img_path, roi=roi, return_hsv_values=True)
            if os.path.getsize(train_file) > 0:
                with open(train_file, 'r') as f:
                    data = json.load(f)
            else:
                data = {'X_tr': [], 'y_tr': []}

            if i == 0:
                data = {'X_tr': [], 'y_tr': []}

            data['X_tr'].extend(hsv_means)
            data['y_tr'].extend(correct_str)

            with open(train_file, 'w') as f:
                json.dump(data, f)


# # ------- Przygotowanie wszystkich obrazków testowych (skopiowanie do jednego folderu i numeracja) -------
# prepare_all_imgs(paths_list, out_dir)


# --------- Zapisanie poprawnych wartości do treningu do pliku .json

# test_all_imgs("all_photos", prepare_data_for_train=True)
#
# with open('color_data.json', 'r') as f:
#     color_data = json.load(f)
#
# print(color_data)

