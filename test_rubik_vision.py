from pathlib import Path
import shutil

import os
import json
from tokenize import TokenInfo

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
                       15: [TileColor.GREEN, TileColor.WHITE, TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.RED],
                       18: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN],
                       21: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.RED],
                       23: [TileColor.GREEN, TileColor.WHITE, TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE],
                       27: [TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE],
                       34: [TileColor.GREEN, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW],
                       36: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.RED],
                       37: [TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.YELLOW],
                       41: [TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE],
                       47: [TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN],
                       49: [TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                       51: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.GREEN],
                       54: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE],
                       58: [TileColor.GREEN, TileColor.GREEN, TileColor.BLUE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE],
                       61: [TileColor.YELLOW, TileColor.YELLOW, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.BLUE],
                       65: [TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN],
                       66: [TileColor.RED, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE],
                       74: [TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
                       77: [TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.ORANGE],
                       80: [TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN],
                       82: [TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.BLUE],
                       86: [TileColor.ORANGE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
                       104: [TileColor.GREEN, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                       108: [TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.ORANGE],
                       116: [TileColor.BLUE, TileColor.GREEN, TileColor.BLUE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.RED],
                       120: [TileColor.GREEN, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE],
                       127: [TileColor.BLUE, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE],
                       129: [TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE, TileColor.RED, TileColor.BLUE],
                       134: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED],
                       136: [TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE],
                       137: [TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.ORANGE, TileColor.GREEN],
                       140: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.WHITE],
                       141: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.BLUE, TileColor.RED],
                       144: [TileColor.ORANGE, TileColor.YELLOW, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW],
                       145: [TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
                       146: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.YELLOW, TileColor.BLUE, TileColor.ORANGE, TileColor.YELLOW, TileColor.RED],
                       148: [TileColor.YELLOW, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.WHITE],
                       150: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.GREEN, TileColor.YELLOW, TileColor.RED, TileColor.RED],
                       153: [TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.BLUE, TileColor.RED, TileColor.ORANGE, TileColor.BLUE],
                       155: [TileColor.ORANGE, TileColor.GREEN, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE],
                       158: [TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.YELLOW, TileColor.GREEN, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.GREEN],
                       159: [TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
                       162: [TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.GREEN],
                       164: [TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.GREEN],
                       166: [TileColor.BLUE, TileColor.ORANGE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED],
                       168: [TileColor.ORANGE, TileColor.ORANGE, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.ORANGE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE],
                       174: [TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.ORANGE, TileColor.ORANGE],
                       181: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.WHITE, TileColor.YELLOW, TileColor.GREEN, TileColor.GREEN, TileColor.GREEN],
                       188: [TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.ORANGE, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.GREEN, TileColor.WHITE],
                       189: [TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN],
                       196: [TileColor.ORANGE, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE],
                       198: [TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.ORANGE],
                       206: [TileColor.RED, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.GREEN, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.YELLOW],
                       207: [TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.WHITE, TileColor.ORANGE, TileColor.ORANGE, TileColor.WHITE],
                       214: [TileColor.YELLOW, TileColor.ORANGE, TileColor.GREEN, TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
                       216: [TileColor.BLUE, TileColor.WHITE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.BLUE],
                       217: [TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.BLUE, TileColor.ORANGE, TileColor.GREEN, TileColor.WHITE],
                       220: [TileColor.ORANGE, TileColor.BLUE, TileColor.YELLOW, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN, TileColor.BLUE],
                       224: [TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.BLUE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.RED, TileColor.GREEN],
                       226: [TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.GREEN, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.WHITE],
                       229: [TileColor.YELLOW, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.RED, TileColor.WHITE],
                       230: [TileColor.GREEN, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE, TileColor.GREEN, TileColor.GREEN, TileColor.RED],
                       232: [TileColor.ORANGE, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.WHITE],
                       241: [TileColor.ORANGE, TileColor.WHITE, TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.GREEN],
                       244: [TileColor.YELLOW, TileColor.WHITE, TileColor.RED, TileColor.RED, TileColor.YELLOW, TileColor.YELLOW, TileColor.ORANGE, TileColor.ORANGE, TileColor.ORANGE],
                       246: [TileColor.BLUE, TileColor.GREEN, TileColor.ORANGE, TileColor.BLUE, TileColor.ORANGE, TileColor.ORANGE, TileColor.RED, TileColor.YELLOW, TileColor.GREEN],
                       249: [TileColor.RED, TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.YELLOW, TileColor.ORANGE, TileColor.YELLOW, TileColor.BLUE, TileColor.GREEN],
                       250: [TileColor.ORANGE, TileColor.WHITE, TileColor.YELLOW, TileColor.RED, TileColor.WHITE, TileColor.RED, TileColor.WHITE, TileColor.WHITE, TileColor.RED],
                       254: [TileColor.RED, TileColor.RED, TileColor.BLUE, TileColor.BLUE, TileColor.RED, TileColor.BLUE, TileColor.WHITE, TileColor.BLUE, TileColor.YELLOW],
                       255: [TileColor.RED, TileColor.GREEN, TileColor.WHITE, TileColor.WHITE, TileColor.BLUE, TileColor.ORANGE, TileColor.BLUE, TileColor.BLUE, TileColor.GREEN],
                       257: [TileColor.ORANGE, TileColor.YELLOW, TileColor.WHITE, TileColor.WHITE, TileColor.GREEN, TileColor.RED, TileColor.RED, TileColor.GREEN, TileColor.GREEN],
                      }


tile_colors_strings = {TileColor.WHITE: 'W', TileColor.GREEN: 'G', TileColor.RED: 'R', TileColor.BLUE: 'B',
                       TileColor.ORANGE: 'O', TileColor.YELLOW: 'Y'}


def test_all_imgs(dir, prepare_data_for_train=False):
    path = Path("./" + dir)
    imgs_num = sum(1 for p in path.iterdir() if p.is_file())
    all_imgs_idx = np.arange(imgs_num)
    all_imgs_train_idx = np.array(list(correct_tile_colors_train.keys()))
    all_imgs_test_idx = np.setdiff1d(all_imgs_idx, all_imgs_train_idx)
    for i, correct in correct_tile_colors_train.items():
        if i in roi_dict.keys():
            roi = roi_dict[i]
        else:
            keys = np.array([k for k, v in roi_dict.items()])
            keys_lower = keys[keys < i]
            roi = roi_dict[keys_lower[-1]]

        img_path = dir + "/" + str(i) + ".jpg"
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


# # --------- Zapisanie poprawnych wartości do treningu do pliku .json

# test_all_imgs("all_photos", prepare_data_for_train=True)

# with open('color_data.json', 'r') as f:
#     color_data = json.load(f)
#
# xtr = color_data['X_tr']
# ytr = color_data['y_tr']
#
# for i in range(len(xtr)):
#     keys = list(correct_tile_colors_train.keys())
#     print(keys[i//9], "-> ", xtr[i], ": ", ytr[i])

