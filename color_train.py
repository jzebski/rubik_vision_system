from sklearn.neighbors import KNeighborsClassifier
import numpy as np

import os
import json
import joblib

from tile_color import TileColor
from rubik_vision_2 import hsv_to_cart
from test_rubik_vision import tile_colors_strings


def train_colors_model():
    X_tr = np.array([
        [0, 30, 180], [0, 50, 160], [0, 20, 200],           # WHITE
        [0, 200, 180], [175, 200, 180], [179, 210, 170],    # RED
        [10, 200, 180], [15, 190, 170],                     # ORANGE
        [25, 200, 180], [30, 180, 190],                     # YELLOW
        [50, 180, 120], [65, 200, 100],                     # GREEN
        [100, 200, 120], [115, 220, 100]                    # BLUE
    ])

    X_tr_updated = np.array([hsv_to_cart(sample) for sample in X_tr])

    y_tr = np.array([tile_colors_strings[col] for col in [
        TileColor.WHITE, TileColor.WHITE, TileColor.WHITE,
        TileColor.RED, TileColor.RED, TileColor.RED,
        TileColor.ORANGE, TileColor.ORANGE,
        TileColor.YELLOW, TileColor.YELLOW,
        TileColor.GREEN, TileColor.GREEN,
        TileColor.BLUE, TileColor.BLUE
        ]
    ])

    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(X_tr_updated, y_tr)

    joblib.dump(model, 'color_classifier.pkl')
    print("Zapisano model KNN do klasyfikacji kolorów")


def train_colors_model_from_file(file):
    if os.path.getsize(file) > 0:
        with open(file, 'r') as f:
            data = json.load(f)
    else:
        raise Exception("Błąd - pusty plik treningowy")

    X_tr = data["X_tr"]
    y_tr = data["y_tr"]

    X_tr_updated = np.array([hsv_to_cart(sample) for sample in X_tr])

    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(X_tr_updated, y_tr)

    joblib.dump(model, 'color_classifier.pkl')
    print("Zapisano model KNN do klasyfikacji kolorów")


# train_colors_model()
# train_colors_model_from_file("color_data.json")