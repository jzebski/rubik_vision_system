from sklearn.neighbors import KNeighborsClassifier
import numpy as np
import joblib

from tile_color import TileColor
from rubik_vision_2 import hsv_to_cart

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

    y_tr = np.array([col.name for col in [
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


# train_colors_model()