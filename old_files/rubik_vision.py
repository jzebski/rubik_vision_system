import time

import cv2
import numpy as np
from scipy.stats import circstd, circmean

from tile_color import TileColor

from typing import List, cast

glob_tiles_list = []


# FUNKCJA do sprawdzania, czy trzy punkty są współliniowe
# WEJŚCIA:
#   -> współrzędne 3 punktów
# WYJŚCIA:
#   -> wyznacznik macierzy współliniowości (im bliższy 0, tym punkty bardziej dopasowują
#      się do linii prostej)
def are_collinear(p1, p2, p3):
    mat = np.array([[p1[0], p1[1], 1],
                    [p2[0], p2[1], 1],
                    [p3[0], p3[1], 1]])
    return np.linalg.det(mat)


# FUNKCJA upraszczająca wielokąt do kształtu czworokąta
#   Sprawdza trójkami kolejne wierzchołki i eliminuje, te które są najbliższe współliniowym
#   Zadaniem funkcji jest upraszczanie konturów kafelków kostki do prostokąta/kwadratu
# WEJŚCIA:
#   -> wierzchołki wielokąta reprezentującego kontur znaleziony funkcją cv2.findContours
#   i uproszczonego funkcją cv2.approxPolyDP
# WYJŚCIA:
#   -> wierzchołki czworokąta będącego przybliżeniem konturu (w liczbie 4)
def extract_square(all_nodes):
    square = np.array(all_nodes[:].ravel())
    square = np.resize(square, (len(square) // 2, 2))
    while len(square) > 4:
        min_det = 1e6
        i_rem_p = None
        for i in range(len(square)):
            p_1 = square[i % len(square)]
            p_2 = square[(i + 1) % len(square)]
            p_3 = square[(i + 2) % len(square)]
            det = abs(are_collinear(p_1, p_2, p_3))
            if min_det > det:
                min_det = det
                i_rem_p = (i + 1) % len(square)
        square = np.delete(square, i_rem_p, 0)
    return square


# FUNKCJA do oceny, czy czworokąt reprezentujący kontur ma kształt zbliżony do kwadratu
#   Sprawdza, czy długości boków czworokąta są zbliżone, czy długości przekątnych
#   są zbliżone i odpowiednie dla kwadratu oraz czy jeden z kątów wewnętrznych jest
#   w przybliżeniu kątem prostym -> Jeśli tak, zwraca True
# WEJŚCIA:
#   -> wierzchołki czworokąta
#   -> dokładność oceny (współczynnik określający dopuszczalną rozbieżność metryk wspomnianych powyżej
#   -> zmienna pomocnicza, do wypisania przebiegu funkcji
# WYJŚCIA:
#   -> wynik oceny: True, jeśli czworokąt jest w przybliżeniu kwadratem
def check_square_and_color(vertices, img_hsv, img_rgb, eps=0.05, calculations_known=False, basic_conditions=True, prev_calcs=None, rect_mode=False, print_log=False, draw_img=False, img_to_draw=None):
    if calculations_known:
        if basic_conditions:
            if prev_calcs is not None:
                if len(prev_calcs) == 4:
                    first_edge = prev_calcs[0]
                    for ed in prev_calcs[1:]:
                       if ed >= eps*first_edge:
                           return False, True, prev_calcs
                    return True, True, prev_calcs
        else:
            return False, False, None
        return False, True, prev_calcs

    else:
        if print_log and draw_img:
            if img_to_draw is not None:
                draw_square(img_to_draw, vertices, [127, 127, 127], thickness=4)
                cv2.imshow("Kontur po konturze (po uproszczeniu do czworokątów)", img_to_draw)
                cv2.waitKey(10)

        if print_log:
            print("\nNowy kontur: ")
        edge_length_diff_list = []
        first_edge_l = None
        edge_mean = 0
        edges_list = []
        for i in range(len(vertices)):
            p0 = vertices[(i-1) % 4]
            p1 = vertices[i % 4]
            p2 = vertices[(i+1) % 4]

            v1 = np.array([p0[0] - p1[0], p0[1] - p1[1]])
            v2 = np.array([p2[0] - p1[0], p2[1] - p1[1]])

            len_v1 = np.linalg.norm(v1)
            len_v2 = np.linalg.norm(v2)

            if len_v1 > 0 and len_v2 > 0:
                check_perpendicular = np.dot(v1, v2) / (len_v1 * len_v2)
                angle_rad_incorrect = (abs(check_perpendicular) > 0.55)

                if angle_rad_incorrect:
                    if print_log:
                        print(f"Odrzucono: Kąt przy wierzchołku {i} zbyt odchylony od "
                              f"90 stopni (cos = {round(check_perpendicular, 3)})")
                    return False, False, None

            if first_edge_l is None:
                first_edge_l = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
                edge_length_diff_list.append(first_edge_l)
                edge_mean += first_edge_l
                edges_list.append(first_edge_l)
                if print_log:
                    print("Długość pierwszej krawędzi: ", first_edge_l)
            else:
                edge_l = np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
                edges_list.append(edge_l)
                edge_mean += edge_l
                if print_log:
                    print("Długość krawędzi: ", edge_l)

                edge_length_diff = abs(edge_l - first_edge_l)
                edge_length_diff_list.append(edge_length_diff)

        edge_mean /= 4
        edge_too_short = (edge_mean <= 0.05 * img_hsv.shape[0])
        edge_too_long = (max(edges_list) > 0.3 * min(img_hsv.shape[:1])) and not rect_mode
        longer_shorter_edge_diff = (max(edges_list) > 1.7 * min(edges_list)) and not rect_mode
        edge_short_and_rect = ((edge_mean <= 0.06 * img_hsv.shape[0]) and (max(edges_list) > 1.5 * min(edges_list))
                               and not rect_mode)
        if edge_too_short or edge_too_long or longer_shorter_edge_diff or edge_short_and_rect:
            if print_log:
                print("Czy krawędzie za krótkie? ", edge_too_short)
                print("Czy krawędzie za długie? ", edge_too_long)
                print("Czy stosunek krawędzi krótszej do dłuższej niewłaściwy? ", longer_shorter_edge_diff)
                print("Czy kontur zbyt mały i zbyt wydłużony jednocześnie? ", edge_short_and_rect)
            return False, False, None

        if print_log:
            print(f"Średnia długość krawędzi kostki: {round(edge_mean, 2)}")

        inn_cont = inner_contour(vertices, k=0.65)

        hsv_mean, _ = colors_mean_std_minmax_in_circuit(img_hsv, inn_cont)
        _, rgb_std = colors_mean_std_minmax_in_circuit(img_rgb, inn_cont)

        if not is_color_correct([hsv_mean]):
            return False, False, None

        if print_log:
            print("\nŚrednia pikseli dla HSV: ", hsv_mean)
            print("Odch. standardowe pikseli dla RGB ", rgb_std)

        if check_color_uniformity(rgb_std)[0]:
            if print_log:
                print("Kolor konturu jednolity")
        else:
            if print_log:
                print("Kolor konturu niejednolity")
            return False, False, None

        for el in edge_length_diff_list[1:]:
            if el >= eps * first_edge_l:
                return False, True, edge_length_diff_list

        if print_log:
            print("Warunki spełnione\n")
        return True, True, edge_length_diff_list


def check_color_uniformity_hsv(col_mean, col_std, h_std_max=15, s_std_max=35, v_std_max=35):
    _, s_m, _ = col_mean
    h_std, s_std, v_std = col_std

    if s_m < 35:
        return v_std < v_std_max
    else:
        return h_std < h_std_max and s_std < s_std_max and v_std < v_std_max


def check_color_uniformity(col_std, r_std_max=14, g_std_max=14, b_std_max=14):
    r_std, g_std, b_std = col_std
    std_sum = r_std + g_std + b_std
    return r_std < r_std_max and g_std < g_std_max and b_std < b_std_max, std_sum


# FUNKCJA do obliczania średniej wartości składowej H barw listy pikseli w przestrzeni HSV
#   Średnia arytmetyczna nie sprawdza się, gdyż składowa H jest opisana kątem na kole barw
# WEJŚCIA:
#   -> Lista wartości składowych H różnych pikseli
# WYJŚCIA:
#   -> Uśredniona wartość składowej H dla listy wejściowej pikseli
def h_mean(h_list):
    h_arr = np.array(h_list)
    alfa = h_arr * np.pi/90
    xi = np.cos(alfa)
    yi = np.sin(alfa)
    xi_m = np.mean(xi)
    yi_m = np.mean(yi)
    alfa_prim = np.atan2(yi_m, xi_m)
    h_m = int(((alfa_prim * 90)/np.pi)) % 180
    return h_m


# FUNKCJA do obliczania średniej wartości wszystkich składowych barw listy pikseli w przestrzeni HSV
#   Rezultat funkcji służy do klasyfikacji barwy kafelka kostki
#   Dla przyspieszenia obliczeń nie oblicza się średniej wszystkich pikseli należących do kafelka
#   kostki. Wybieranych jest kilka pikseli reprezentatywnych oraz kontekst k_size x k_size
#   wokół każdego z nich. Wynikiem funkcji jest średnia barwa wszystkich pikseli wchodzących
#   w skład wszystkich tych kontekstów
# WEJŚCIA:
#   -> Obrazek wejściowy (w przestrzeni HSV)
#   -> Lista współrzędnych pikseli do wyznaczenia średniej
#   -> Rozmiar kontekstu wokół każdego z pikseli wejściowych
# WYJŚCIA:
#   -> Uśredniona wartość wszystkich składowych HSV dla listy wejściowej pikseli
def colors_mean_in_squares(img, tiles_points, k_size):
    colors = []
    for tile in tiles_points:
        s = np.array([0, 0, 0])
        hs_list = []
        for (x, y) in tile:
            sq = img[(y - k_size//2):(y + 1 + k_size//2), (x - k_size//2):(x + 1 + k_size//2), :]
            h = sq[:, :, 0]
            s += np.round(np.sum(sq, axis=(0, 1))/(k_size**2)).astype(int)
            hs_list.append(h_mean(h))
        s = s//len(tile)
        hs = h_mean(hs_list)
        s[0] = hs
        colors.append(s)
    return colors


# FUNKCJA służąca do wyznaczenia średniej i odchylenia standardowego składowych pikseli wzdłuż konturu dla późniejszej
# analizy tego konturu pod kątem jego przynależności do zbioru konturów kafelków kostki
def colors_mean_std_minmax_in_circuit(img, nodes):
    colors = None
    for i in range(len(nodes)):
        node1 = nodes[i % len(nodes)]
        node2 = nodes[(i + 1) % len(nodes)]
        pix_line, x, y = get_line_pixels(img, node1, node2)
        if colors is None:
            colors = pix_line[:(-1), :].copy()
        else:
            colors = np.vstack((colors, pix_line[:(-1), :]))

    col_mean = list(np.mean(colors, axis=0))
    hs = h_mean(colors[:, 0])
    col_mean[0] = np.float64(hs)

    col_std = list(np.std(colors, axis=0))
    hstd = circstd(colors[:, 0], high=180, low=0)
    col_std[0] = hstd

    return col_mean, col_std


# FUNKCJA służąca do wyznaczenia średniej i odchylenia standardowego składowych pikseli wzdłuż konturu dla późniejszej
# analizy tego konturu pod kątem jego przynależności do zbioru konturów kafelków kostki
# -> Wersja dla RGB
def colors_mean_std_minmax_in_circuit_rgb(img, nodes):
    colors = None
    for i in range(len(nodes)):
        node1 = nodes[i % len(nodes)]
        node2 = nodes[(i + 1) % len(nodes)]
        pix_line, x, y = get_line_pixels(img, node1, node2)
        if colors is None:
            colors = pix_line[:(-1), :].copy()
        else:
            colors = np.vstack((colors, pix_line[:(-1), :]))

    col_mean = list(np.mean(colors, axis=0).astype('int'))
    col_std = list(np.std(colors, axis=0).astype('int'))

    return col_mean, col_std


# FUNKCJA do wyznaczenia wewnętrznego konturu dla konturu podanego (używana do pozyskania pełnego przekroju pikseli
# kafelka kostki
def inner_contour(nodes, k=0.75):
    new_nodes = [0 for _ in range(4)]
    nodes = np.array(nodes)
    s1 = np.array(half_point(nodes[0], nodes[2]))
    s2 = np.array(half_point(nodes[1], nodes[3]))
    new_nodes[0] = (k * nodes[0] + (1 - k) * s1).astype('int')
    new_nodes[2] = (k * nodes[2] + (1 - k) * s1).astype('int')
    new_nodes[1] = (k * nodes[1] + (1 - k) * s2).astype('int')
    new_nodes[3] = (k * nodes[3] + (1 - k) * s2).astype('int')
    return new_nodes


# FUNKCJA do obliczania współrzędnej punktu pośrodku dwóch punktów
# WEJŚCIA:
#   -> Współrzędne punktów brzegowych
# WYJŚCIA:
#   -> Współrzędna punktu leżącego na środku punktów wejściowych
def half_point(p1, p2):
    half_x = int((p1[0] + p2[0])/2)
    half_y = int((p1[1] + p2[1])/2)
    return [half_x, half_y]


# FUNKCJA do obliczania współrzędnej punktu dzielącego odległość między punktami brzegowymi
# w stosunku 2:1
# WEJŚCIA:
#   -> Współrzędne punktów brzegowych
# WYJŚCIA:
#   -> Współrzędna punktu dzielącego odległość między punktami brzegowymi w stosunku 2:1
def two_third_point(p1, p2):
    two_third_x = int((p1[0] + 2*p2[0])/3)
    two_third_y = int((p1[1] + 2*p2[1])/3)
    return [two_third_x, two_third_y]


# FUNKCJA do "obrócenia ścianki kostki"
#   Ścianka kostki jest reprezentowana przez listę barw odpowiadających kafelkom znajdującym
#   się na niej (indeksowanych od lewej do prawej i od góry do dołu). Obrócenie ścianki zmienia
#   zatem kolejność barw w tej reprezentacji
# WEJŚCIA:
#   -> Lista barw odpowiadających kafelkom na ściance kostki
#   -> Współczynnik kąta obrotu (mnożony przez 90 stopni) w kierunku przeciwnym do wskazówek zegara
# WYJŚCIA:
#   -> Lista barw obróconej ścianki kostki
def rotate_wall(tile_colors, deg):
    new_tile_colors = [None for _ in range(len(tile_colors))]
    if deg == 0:
        new_tile_colors = tile_colors[:]
    elif deg == 1:
        new_tile_colors[0] = tile_colors[2]
        new_tile_colors[1] = tile_colors[5]
        new_tile_colors[2] = tile_colors[8]
        new_tile_colors[3] = tile_colors[1]
        new_tile_colors[4] = tile_colors[4]
        new_tile_colors[5] = tile_colors[7]
        new_tile_colors[6] = tile_colors[0]
        new_tile_colors[7] = tile_colors[3]
        new_tile_colors[8] = tile_colors[6]
    elif deg == 2:
        new_tile_colors = tile_colors[::-1]
    elif deg == 3:
        new_tile_colors[0] = tile_colors[6]
        new_tile_colors[1] = tile_colors[3]
        new_tile_colors[2] = tile_colors[0]
        new_tile_colors[3] = tile_colors[7]
        new_tile_colors[4] = tile_colors[4]
        new_tile_colors[5] = tile_colors[1]
        new_tile_colors[6] = tile_colors[8]
        new_tile_colors[7] = tile_colors[5]
        new_tile_colors[8] = tile_colors[2]
    else:
        raise Exception("Niepoprawny kąt obrotu")
    return new_tile_colors


# FUNKCJA służąca do wyznaczenia punktów reprezentatywnych kafelka kostki
#   Punkty reprezentatywne służą do wyznaczenia średniej wartości składowych barw kafelka kostki (szybsze obliczenia
#   niż w przypadku wyznaczania średniej z wszystkich pikseli kafelka przy zachowaniu dużej dokładności)
# WEJŚCIA:
#   -> Współrzędne wierzchołków kafelka
# WYJŚCIA:
#   -> lista punktów reprezentatywnych (środek kwadratu oraz po 2 punkty leżące na każdej przekątnej)
def char_square_points(nodes, only_mid=False):
    s1 = [((nodes[0][0] + nodes[2][0]) / 2), ((nodes[0][1] + nodes[2][1]) / 2)]
    s2 = [((nodes[1][0] + nodes[3][0]) / 2), ((nodes[1][1] + nodes[3][1]) / 2)]
    p0 = [int((s1[0] + s2[0]) / 2), int((s1[1] + s2[1]) / 2)]
    if only_mid:
        return p0
    p1 = [int((nodes[0][0] + p0[0]) / 2), int((nodes[0][1] + p0[1])/2)]
    p2 = [int((nodes[1][0] + p0[0]) / 2), int((nodes[1][1] + p0[1])/2)]
    p3 = [int((nodes[2][0] + p0[0]) / 2), int((nodes[2][1] + p0[1])/2)]
    p4 = [int((nodes[3][0] + p0[0]) / 2), int((nodes[3][1] + p0[1])/2)]
    return [p0, p1, p2, p3, p4]


def tile_length_approx(nodes):
    tile_len = 0
    for i in range(len(nodes)):
        node1 = nodes[i % 4]
        node2 = nodes[(i+1) % 4]
        tile_len += np.linalg.norm(node1 - node2)
    tile_len /= 4
    return tile_len


# FUNKCJA służąca do wyznaczenia punktów reprezentatywnych kafelka kostki (wersja 2 - nie znamy wierzchołków kwadratu,
# znamy jego środek oraz średnią długość boku)
#   Wystarczy zatem wybrać kilka punktów leżących od środka w promieniu niższym niż połowa długości boku
#   (wliczając margines)
# WEJŚCIA:
#   -> Współrzędna środka kwadratu
#   -> Średnia długość boku kwadratu
# WYJŚCIA:
#   -> Lista punktów reprezentatywnych (środek kwadratu oraz po 2 punkty leżące na każdej przekątnej)
def char_square_points_from_center(center, edge_len):
    edge_len *= 0.2
    center = np.array(center).astype(int)
    p1 = (center + np.array([edge_len, edge_len])).astype(int)
    p2 = (center + np.array([edge_len, -edge_len])).astype(int)
    p3 = (center - np.array([edge_len, edge_len])).astype(int)
    p4 = (center - np.array([edge_len, -edge_len])).astype(int)
    return [center, p1, p2, p3, p4]


# FUNKCJA służąca do wyznaczenia listy współrzędnych wszystkich punktów interpolacji liniowej między punktami brzegowymi
#   Współrzędne wyznaczonych punktów są następnie wykorzystywane w aproksymacji położenia środków kafelków, których
#   kontury nie zostały znalezione - w przypadku gdy brakuje całej krawędzi kostki, "kandydatów na jej położenie" jest
#   kilka. Wówczas dla każdego z nich sprawdza się barwy pikseli leżących na odcinku pomiędzy środkami kafelków
#   skrajnych dla tej "potencjalnej krawędzi". W praktyce poszukuje się minimów lokalnych, sprawdza ich liczbę
#   i rozmieszczenie (powinny być 2 - są to łączenia między kafelkami o barwie ciemniejszej od kolorów kafelków)
# WEJŚCIA:
#   -> Obrazek wejściowy w przestrzeni HSV
#   -> Współrzędne środków kafelków skrajnych dla "potencjalnej krawędzi" kostki
# WYJŚCIA:
#   -> Lista barw wszystkich pikseli leżących na odcinku między pikselami brzegowymi
#   -> Lista współrzędnych x-owych i y-owych wszystich pikseli leżących na odcinku między pikselami brzegowymi
def get_line_pixels(img, pt1, pt2):
    x0, y0 = pt1
    x1, y1 = pt2
    num_pixels = max(abs(x1 - x0), abs(y1 - y0)) + 1
    x_coords = np.linspace(x0, x1, num_pixels).astype(int)
    y_coords = np.linspace(y0, y1, num_pixels).astype(int)
    line_pixels = img[y_coords, x_coords]
    return line_pixels, x_coords, y_coords


# FUNKCJA sortująca punkty po współrzędnej x-owej
def sort_by_x(points):
    return np.argsort(points[:, 0], kind='stable')


# FUNKCJA sortująca punkty po współrzędnej y-owej
def sort_by_y(points):
    return np.argsort(points[:, 1], kind='stable')


# FUNKCJA sprawdzająca poprawność koloru (poprawny kolor to jedna z barw kafelków kostki)
def is_color_correct(hsv):
    h = hsv[0][0]
    s = hsv[0][1]
    v = hsv[0][2]
    return (
            (s < 67 and s > 15 and v > 135 and v < 215) or
            (v > 245) or
            ((h < 1 or h > 165) and s > 100 and v > 100) or
            (1 <= h < 21 and s > 80 and v > 100) or
            (21 <= h < 40 and s > 65 and v > 100) or
            (40 <= h < 85 and s > 80 and v > 60) or
            (90 <= h < 130 and s > 100 and v > 60)
    )

def is_color_in_range(hsv):
    h = hsv[0][0]
    s = hsv[0][1]
    v = hsv[0][2]
    return (
            (s < 65 and v > 135) or
            ((h < 1 or h > 165) and s > 100 and v > 100) or
            (1 <= h < 21 and s > 80 and v > 100) or
            (21 <= h < 40 and s > 65 and v > 100) or
            (40 <= h < 85 and s > 80 and v > 60) or
            (90 <= h < 130 and s > 100 and v > 60)
    )

# FUNKCJA umożliwiająca narysowanie kwadratowego konturu
def draw_square(img, vertices, color=None, thickness=1):
    if color is None:
        color = [0, 0, 0]
    for sq_num in range(4):
        cv2.line(img, vertices[sq_num % 4], vertices[(sq_num+1) % 4], color, thickness)


# FUNKCJA umożliwiająca narysowanie dowolnego konturu
def draw_contour(img, vertices, color=None, thickness=1):
    len_vertices = np.max(vertices.shape)
    vertices = np.reshape(vertices, (len_vertices, 2))
    if color is None:
        color = [0, 0, 0]
    if color is None:
        color = [0, 0, 0]

    for sq_num in range(len_vertices):
        cv2.line(img, vertices[sq_num % len_vertices], vertices[(sq_num+1) % len_vertices], color, thickness)


# FUNKCJA do skutecznej klasyfikacji odległości pomiędzy 2 i 3 oraz 3 i 4 w macierzy dystansów
def borders_2_3_4(dist_arr_classified, dist_arr, min_dist, b3, b4, base_vect, midpoints, max_ang=2, min_idx=0, print_logs=False):
    if print_logs:
        print("\nWejściowa macierz klas odległości (klas. 2, 3, 4): \n")
        print(dist_arr_classified)
        print("\nWejściowa macierz odległości (klas. 2, 3, 4): \n")
        print(dist_arr)

    new_dist_arr_classified = dist_arr_classified.copy()
    rows, cols = np.indices(new_dist_arr_classified.shape)
    mask_idx = (rows >= min_idx) & (cols >= min_idx)
    mask_23 = (new_dist_arr_classified == 2) | (new_dist_arr_classified == 3)
    mask_34 = (new_dist_arr_classified == 3) | (new_dist_arr_classified == 4)
    mask_234 = (new_dist_arr_classified == 2) | (new_dist_arr_classified == 3) | (new_dist_arr_classified == 4)
    mask_dist_23 = (dist_arr > (b3 - 0.27) * min_dist) & (dist_arr < (b3 + 0.27) * min_dist)
    mask_all_23 = mask_23 & mask_dist_23 & mask_idx
    mask_dist_34 = (dist_arr > (b4 - 0.15) * min_dist) & (dist_arr < (b4 + 0.6) * min_dist)
    mask_all_34 = mask_34 & mask_dist_34 & mask_idx
    mask_dist_234 = (dist_arr > (b3 - 0.3) * min_dist) & (dist_arr < (b4 + 0.6) * min_dist)
    mask_all_234 = mask_234 & mask_dist_234 & mask_idx

    check_vect = midpoints[:, np.newaxis, :] - midpoints[np.newaxis, :, :]
    len_vb = np.sqrt(base_vect[0]**2 + base_vect[1]**2)
    len_vc = np.linalg.norm(check_vect, axis=2)
    len_vc[len_vc == 0] = 1.0
    vb = np.array([base_vect[0]/len_vb, base_vect[1]/len_vb])
    vc = check_vect / len_vc[:, :, np.newaxis]

    check_perpendicular = vb[0] * vc[:, :, 0] + vb[1] * vc[:, :, 1]
    check_parallel = vb[0] * vc[:, :, 1] - vb[1] * vc[:, :, 0]
    ang_rad = np.arctan2(check_parallel, check_perpendicular)
    ang_deg = np.degrees(ang_rad)
    ang_deg_0_90 = ang_deg % 90

    # klasa 2: kąt 0 lub 90
    # klasa 3: kąt 26 lub 64
    # klasa 4: kąt 45
    mask_2 = (ang_deg_0_90 < 13) | (ang_deg_0_90 > 77)
    mask_3 = ((ang_deg_0_90 >= 13) & (ang_deg_0_90 < 35)) | ((ang_deg_0_90 > 55) & (ang_deg_0_90 <= 77))
    mask_4 = (ang_deg_0_90 >= 35) & (ang_deg_0_90 <= 55)

    mask_2_undoubt = (ang_deg_0_90 < max_ang) | (ang_deg_0_90 > (90 - max_ang))
    mask_3_undoubt = ((ang_deg_0_90 > (26 - max_ang)) & (ang_deg_0_90 < (26 + max_ang))) | ((ang_deg_0_90 >
                                                                    (64 - max_ang)) & (ang_deg_0_90 < (64 + max_ang)))
    mask_4_undoubt = (ang_deg_0_90 > (45 - max_ang)) & (ang_deg_0_90 < (45 + max_ang))


    if print_logs:
        print("\nMin_dist: ", min_dist)
        print("Wektor bazowy: ", base_vect)
        print("\nMacierz prostopadłości: \n", np.abs(check_perpendicular))
        print("\nMacierz równoległości: \n", np.abs(check_parallel))
        print("\nMacierz wszystkich elementów klasy 2 i 3: \n", mask_all_23)
        print("\nMacierz elementów klasy 2 i 3 (tylko na podstawie odległości): \n", mask_dist_23)
        print("\nMacierz wszystkich elementów klasy 3 i 4: \n", mask_all_34)
        print("\nMacierz elementów klasy 3 i 4 (tylko na podstawie odległości): \n", mask_dist_34)
        print("\nMacierz wszystkich elementów klasy 2, 3 i 4: \n", mask_all_234)
        print("\nMacierz elementów klasy 2 (na bazie kąta): \n", mask_2)
        print("\nMacierz elementów klasy 3 (na bazie kąta): \n", mask_3)
        print("\nMacierz elementów klasy 4 (na bazie kąta): \n", mask_4)
        print("\nMacierz elementów klasy 2 - pewniki (na bazie kąta ): \n", mask_2_undoubt)
        print("\nMacierz elementów klasy 3 - pewniki (na bazie kąta): \n", mask_3_undoubt)
        print("\nMacierz elementów klasy 4 - pewniki (na bazie kąta): \n", mask_4_undoubt)
        print("\nMacierz kątów: (w przedziale 0-90 stopni)\n", ang_deg_0_90)

    new_dist_arr_classified[(mask_all_23 & mask_2 & ~mask_2_undoubt) | (mask_all_234 & mask_2_undoubt)] = 2
    new_dist_arr_classified[((mask_all_23 & mask_3 & ~mask_3_undoubt) | (mask_all_34 & mask_3 & ~mask_3_undoubt)) |
                            (mask_all_234 & mask_3_undoubt)] = 3
    new_dist_arr_classified[(mask_all_34 & mask_4 & ~mask_4_undoubt) & (mask_all_234 & mask_2_undoubt)] = 4

    return new_dist_arr_classified


# FUNKCJA do skutecznej klasyfikacji odległości pomiędzy 1 i 2
def borders_1_2(dist_arr_classified, dist_arr, min_dist, b2, base_vect, midpoints, tol=0.39, min_idx=0, print_logs=False):
    if print_logs:
        print("\nWejściowa macierz klas odległości (klas. 1, 2): \n")
        print(dist_arr_classified)
        print("\nWejściowa macierz odległości (klas. 2, 3, 4): \n")
        print(dist_arr)

    new_dist_arr_classified = dist_arr_classified.copy()
    rows, cols = np.indices(new_dist_arr_classified.shape)
    mask_idx = (rows >= min_idx) & (cols >= min_idx)
    mask_12 = (new_dist_arr_classified == 1) | (new_dist_arr_classified == 2)
    mask_dist = (dist_arr > (b2 - 0.35) * min_dist) & (dist_arr < (b2 + 0.35) * min_dist)
    mask_all = mask_12 & mask_dist & mask_idx

    check_vect = midpoints[:, np.newaxis, :] - midpoints[np.newaxis, :, :]
    len_vb = np.sqrt(base_vect[0]**2 + base_vect[1]**2)
    len_vc = np.linalg.norm(check_vect, axis=2)
    len_vc[len_vc == 0] = 1.0
    vb = np.array([base_vect[0]/len_vb, base_vect[1]/len_vb])
    vc = check_vect / len_vc[:, :, np.newaxis]

    check_perpendicular = vb[0] * vc[:, :, 0] + vb[1] * vc[:, :, 1]
    check_parallel = vb[0] * vc[:, :, 1] - vb[1] * vc[:, :, 0]

    is_perpendicular = np.abs(check_perpendicular) <= tol
    is_parallel = np.abs(check_parallel) <= tol

    mask_res = is_perpendicular | is_parallel

    if print_logs:
        print("\nMin_dist: ", min_dist)
        print("Tolerancja ", tol)
        print("Wektor bazowy: ", base_vect)
        print("\nMacierz prostopadłości: \n", np.abs(check_perpendicular))
        print("\nMacierz równoległości: \n", np.abs(check_parallel))
        print("\nMacierz prostopadłości - True/False: \n", is_perpendicular)
        print("\nMacierz równoległości - True/False: \n", is_parallel)
        print("\nMacierz wynikowa: czy prostopadła/równoległa: \n", mask_res)
        print("\nMacierz wszystkich elementów klasy 1 i 2: \n", mask_all)
        print("\nMacierz elementów klasy 1 i 2 (tylko na podstawie odległości): \n", mask_dist)

    new_dist_arr_classified[mask_all & mask_res] = 2
    new_dist_arr_classified[mask_all & ~mask_res] = 1

    return new_dist_arr_classified


# FUNKCJA do skutecznej klasyfikacji odległości pomiędzy odległościami 0 i 1
def borders_0_1(dist_arr_classified, dist_arr, min_dist, b1, base_vect, midpoints, tol=0.39, min_idx=0, print_logs=False):
    if print_logs:
        print("\nWejściowa macierz klas odległości (klas. 0, 1): \n")
        print(dist_arr_classified)
        print("\nWejściowa macierz odległości (klas. 2, 3, 4): \n")
        print(dist_arr)

    new_dist_arr_classified = dist_arr_classified.copy()
    rows, cols = np.indices(new_dist_arr_classified.shape)
    mask_idx = (rows >= min_idx) & (cols >= min_idx)
    mask_01 = (new_dist_arr_classified == 0) | (new_dist_arr_classified == 1)
    mask_dist = (dist_arr > (b1 - 0.25) * min_dist) & (dist_arr < (b1 + 0.25) * min_dist)
    mask_all = mask_01 & mask_dist & mask_idx

    check_vect = midpoints[:, np.newaxis, :] - midpoints[np.newaxis, :, :]
    len_vb = np.sqrt(base_vect[0]**2 + base_vect[1]**2)
    len_vc = np.linalg.norm(check_vect, axis=2)
    len_vc[len_vc == 0] = 1.0
    vb = np.array([base_vect[0]/len_vb, base_vect[1]/len_vb])
    vc = check_vect / len_vc[:, :, np.newaxis]

    check_perpendicular = vb[0] * vc[:, :, 0] + vb[1] * vc[:, :, 1]
    check_parallel = vb[0] * vc[:, :, 1] - vb[1] * vc[:, :, 0]

    is_perpendicular = np.abs(check_perpendicular) <= tol
    is_parallel = np.abs(check_parallel) <= tol

    mask_res = is_perpendicular | is_parallel

    if print_logs:
        print("\nMin_dist: ", min_dist)
        print("Tolerancja ", tol)
        print("Wektor bazowy: ", base_vect)
        print("\nMacierz prostopadłości: \n", np.abs(check_perpendicular))
        print("\nMacierz równoległości: \n", np.abs(check_parallel))
        print("\nMacierz prostopadłości - True/False: \n", is_perpendicular)
        print("\nMacierz równoległości - True/False: \n", is_parallel)
        print("\nMacierz wynikowa: czy prostopadła/równoległa: \n", mask_res)
        print("\nMacierz wszystkich elementów klasy 1 i 2: \n", mask_all)
        print("\nMacierz elementów klasy 1 i 2 (tylko na podstawie odległości): \n", mask_dist)

    new_dist_arr_classified[mask_all & mask_res] = 0
    new_dist_arr_classified[mask_all & ~mask_res] = 1

    return new_dist_arr_classified


# FUNKCJA umożliwiająca wyświetlenie wielu obrazów w jednym oknie o zadanym rozmiarze
def disp_all_imgs_in_window(list_imgs, win_size=(2,5)):
    target_size = (240, 240)
    list_imgs = [cv2.resize(img, target_size) for img in list_imgs]

    rows_nr, cols_nr = win_size
    rows = []
    for i in range(rows_nr):
        rows.append(np.hstack(list_imgs[(cols_nr * i):(cols_nr * (i+1))]))
    grid_image = np.vstack(rows)

    return grid_image


# FUNKCJA do rekonstrukcji siatki kostki
def recover_lost_squares(mid_points, contours, img, im_HSV, img_rgb, edge_length, find_area_k=1.75, print_logs=False, improve_fact=1.2):
    if mid_points is None or ((isinstance(mid_points, List) or isinstance(mid_points, np.ndarray)) and len(mid_points) == 0):
        raise Exception("Nie znaleziono uprzednio żadnego środka - rekonstrukcja niemożliwa")

    start_len = len(mid_points)

    mid_array = np.array(mid_points)
    mid_points_idx = sort_by_y(mid_array)
    mid_array = np.array(mid_array[mid_points_idx])
    mid_points_idx = sort_by_x(mid_array)

    mid_points = mid_array[mid_points_idx]
    if print_logs:
        print("Środki kafelków (przed rekonstrukcją): ", mid_points)

    dist_arr = []
    it = 0
    for mid in mid_points:
        dist_arr.append([])
        for mid2 in mid_points:
            dist = np.sqrt((mid[0] - mid2[0])**2 + (mid[1] - mid2[1])**2)
            dist_arr[it].append(dist)
        it += 1

    dist_arr = np.array(dist_arr).astype(int)
    if print_logs:
        print("\nMacierz dystansów między środkami kafelków (w px):")
        print(dist_arr, "\n")

    dist_arr_inf = np.where(dist_arr == 0, np.inf, dist_arr)
    while True:
        min_dist_num = [3, 6, 8, 12, 12, 12, 12, 12]
        min_num = min_dist_num[len(mid_points) - 6]
        dist_sorted = np.sort(dist_arr_inf, axis=None)
        dist_sorted = dist_sorted[::2]
        if len(mid_points) >= 6:
            min_dist = np.mean(dist_sorted[:min_num])
        else:
            min_dist = edge_length
            min_dist *= improve_fact     # korekta wynikajaca z faktu, że aproksymacja długością krawędzi konturu jest
                                         # zaniżona (gdyż wskutek operacji upraszczania konturów, te mają rozmiar
                                         # zawsze mniejszy od rozmiaru kafelka)
        if len(mid_points) == 1:
            max_dist = min_dist
        else:
            max_dist = int(max(dist_sorted[dist_sorted != np.inf]))
        if (max_dist > 3 * min_dist) and len(mid_points) > 2:
            longest = np.argwhere(dist_arr == max_dist)
            second_longest = np.argwhere(dist_arr == max(dist_arr[dist_arr < max_dist]))
            if longest.shape != (2, 2):
                second_longest = longest[2:, :]
                longest = longest[0:2, :]
            longest_idx = np.unique(longest)
            second_longest_idx = np.unique(second_longest)
            idx_to_remove = np.intersect1d(second_longest_idx, longest_idx)
            if len(idx_to_remove) > 0:
                idx_to_remove = idx_to_remove[0]
            else:
                break
            dist_arr = np.delete(dist_arr, idx_to_remove, axis=0)
            dist_arr = np.delete(dist_arr, idx_to_remove, axis=1)
            dist_arr_inf = np.where(dist_arr == 0, np.inf, dist_arr)
            mid_points = np.delete(mid_points, idx_to_remove, axis=0)

            if print_logs:
                print("Po poprawce: \n", dist_arr, "\n")
                print("Środki kafelków: \n", mid_points, "\n")
        else:
            break
    if print_logs:
        print(f"Szacunkowa długość krawędzi kafelka: {min_dist:2f} \n")
    borders = [0, 1.26, 1.85, 2.22, 2.55, img.shape[0], np.inf]

    # -------------------- OZNACZENIA KLAS ---------------------
    # klasa 0 - obok siebie
    # klasa 1 - krótsza przekątna
    # klasa 2 - sąsiednie wierzchołki lub przeciwległe krawędzie
    # klasa 3 - po literze L
    # klasa 4 - dłuższa przekątna
    # klasa 5 - odległość zerowa

    dist_arr_classified = dist_arr.copy()
    for i in range(len(borders)-1):
        dist_arr_classified = np.where((borders[i]*min_dist < dist_arr_inf), i, dist_arr_classified)
    if print_logs:
        print("Macierz klas odległości między środkami kafelków: ")
        print(dist_arr_classified)

    zero_dist = np.argwhere(dist_arr_classified == 0)
    too_small = False
    if len(zero_dist) == 0:
        too_small = True
    elif len(zero_dist) > 0:
        if len(zero_dist[0]) <= 4:
            too_small = True

    if too_small:
        # print(contours)
        dir_vect = np.array([0, 0])
        for cont in contours:
            cont = cont[np.argsort(cont[:, 0])]
            cont1 = cont[:2, :]
            cont1 = cont1[np.argsort(cont1[:, 1])]
            cont2 = cont[2:, :]
            cont2 = cont2[np.argsort(cont2[:, 1], descending=True)]
            cont = np.vstack((cont1, cont2))
            dir_vect += (cont[1, :] - cont[0, :])
            dir_vect += (cont[2, :] - cont[3, :])
        dir_vect //= (2 * len(contours))
    else:
        dir_vect = mid_points[zero_dist[0][0]] - mid_points[zero_dist[0][1]]

    if min(dir_vect) > 0.15 * max(dir_vect):
        dir_vect = np.array([max(dir_vect), 1])

    dist_arr_classified = borders_2_3_4(dist_arr_classified, dist_arr, min_dist, borders[3], borders[4], dir_vect,
                                        mid_points, print_logs=True)

    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect, mid_points)

    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect, mid_points)

    if print_logs:
        print("Macierz klas odległości między środkami kafelków - zaktualizowana: \n", dist_arr_classified)

    find_radius = min_dist / find_area_k
    min_ij = 0

    # for mid in mid_points:
    #     for m in range(5):
    #         for n in range(5):
    #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
    # cv2.imshow("img", img)
    # cv2.waitKey(0)

    iter = 0
    while len(mid_points) < 9:
        new_points = []
        for i in range(len(mid_points)):
            for j in range(len(mid_points)):
                if dist_arr_classified[i, j] in [1, 4] and ((i >= min_ij) or (j >= min_ij)):
                    s = (mid_points[i] + mid_points[j])/2
                    [x, y] = (mid_points[i] - s)
                    p1 = (s + [-y, x])
                    p1 = p1.astype(int)
                    p2 = (s + [y, -x])
                    p2 = p2.astype(int)

                    new_p1 = True
                    new_p2 = True
                    for mid in mid_points:
                        if np.sqrt((mid[0] - p1[0])**2 + (mid[1] - p1[1])**2) < find_radius:
                            new_p1 = False
                        if np.sqrt((mid[0] - p2[0]) ** 2 + (mid[1] - p2[1]) ** 2) < find_radius:
                            new_p2 = False
                    if new_p1:
                        new_points.append(p1)
                    if new_p2:
                        new_points.append(p2)
                elif len(mid_points) <= 6 and dist_arr_classified[i, j] == 2 and ((i >= min_ij) or (j >= min_ij)):
                    s = ((mid_points[i] + mid_points[j]) / 2).astype(int)
                    new_s = True
                    for mid in mid_points:
                        if np.sqrt((mid[0] - s[0]) ** 2 + (mid[1] - s[1]) ** 2) < find_radius:
                            new_s = False
                    if new_s:
                        new_points.append(s)

                # ---------- Kod pomocniczy do wyświetlenia wszystkich znalezionych środkow w danym momencie ----------

        if len(new_points) == 0:
            # print("1")
            if len(mid_points) < 4:
                if print_logs:
                    print("\nZnaleziono mniej niż 4 punkty")
                    print("...")

                check_nr = 0
                new_point_found = False
                while len(mid_points) < 4:
                    while not new_point_found:
                        new_point_found = False
                        if (check_nr % 2) == 0 and check_nr < 6:
                            diff = (improve_fact * dir_vect).astype('int')
                        elif (check_nr % 2) == 1 and check_nr < 6:
                            diff = (improve_fact * np.array([-dir_vect[1], dir_vect[0]])).astype('int')
                        else:
                            raise Exception("Poszukiwanie kafelków nieudane - sprawdzono wszystkie możliwości")
                        # print("diff: ", diff)
                        # print(mid_points[check_nr // 2])
                        new_p1 = mid_points[check_nr // 2] - diff
                        new_p2 = mid_points[check_nr // 2] + diff

                        if start_len > 1:
                            char_points0 = char_square_points_from_center(new_p1, min_dist)
                        else:
                            char_points0 = char_square_points_from_center(new_p1, 0.5 * min_dist)

                        if start_len > 1:
                            char_points1 = char_square_points_from_center(new_p2, min_dist)
                        else:
                            char_points1 = char_square_points_from_center(new_p2, 0.5 * min_dist)

                        char_points = [char_points0, char_points1]
                        tests_passed = [0, 0]
                        rgb_std_sum = [0, 0]

                        for iter in range(len(char_points)):
                            ch = char_points[iter]
                            hsv_mean, _ = colors_mean_std_minmax_in_circuit(im_HSV, ch)
                            _, rgb_std = colors_mean_std_minmax_in_circuit_rgb(img_rgb, ch)

                            if print_logs:
                                print(f"\nKandydat na nowy kafelek nr {iter + 1}: średnia pikseli dla HSV: {hsv_mean}")
                                print(f"Kandydat na krawędź nr {iter + 1}: odch. standardowe pikseli dla RGB: {rgb_std}")
                            if is_color_correct([hsv_mean]):
                                tests_passed[iter] += 1
                            col_uni, std_sum = check_color_uniformity(rgb_std)
                            if col_uni:
                                tests_passed[iter] += 1
                            rgb_std_sum[iter] = std_sum

                        if print_logs:
                            print(f"\nKandydat nr 1 - liczba testów pozytywnych: {tests_passed[0]}/2")
                            print(f"Kandydat nr 2 - liczba testów pozytywnych: {tests_passed[1]}/2")

                        if tests_passed[0] == 2 and tests_passed[1] == 2:
                            if print_logs:
                                print("Wybrano obie opcje jako kafelki kostki")
                            new_point = [new_p1, new_p2]
                        elif tests_passed[0] > tests_passed[1]:
                            if print_logs:
                                print("Opcję 1. wybrano jako kafelek kostki")
                            new_point = new_p1
                        elif tests_passed[0] < tests_passed[1]:
                            if print_logs:
                                print("Opcję 2. wybrano jako kafelek kostki")
                            new_point = new_p2
                        else:
                            if rgb_std_sum[0] < rgb_std_sum[1]:
                                if print_logs:
                                    print("Kafelek 1. wybrano jako krawędź kostki")
                                new_point = new_p1
                            elif rgb_std_sum[0] > rgb_std_sum[1]:
                                if print_logs:
                                    print("Kafelek 2. wybrano jako krawędź kostki")
                                new_point = new_p2
                            else:
                                raise Exception("Rekonstrukcja niejednoznaczna")

                        known_point = False
                        point1_new = True
                        point2_new = True
                        for mid in mid_points:
                            if not (isinstance(new_point[0], List) or isinstance(new_point[0], np.ndarray)):
                                if np.sqrt((mid[0] - new_point[0])**2 + (mid[1] - new_point[1])**2) < find_radius:
                                    known_point = True
                            else:
                                new_point1, new_point2 = new_point
                                if np.sqrt((mid[0] - new_point1[0]) ** 2 + (mid[1] - new_point1[1]) ** 2) < find_radius:
                                    point1_new = False
                                if np.sqrt((mid[0] - new_point2[0]) ** 2 + (mid[1] - new_point2[1]) ** 2) < find_radius:
                                    point2_new = False
                                if not point1_new and not point2_new:
                                    known_point = True
                                elif point1_new and not point2_new:
                                    new_point = new_point1
                                elif not point1_new and point2_new:
                                    new_point = new_point2

                        if not known_point:
                            new_point_found = True
                        check_nr += 1

                    mid_points = np.vstack((mid_points, new_point))
                    # print("mid_points: ", mid_points)

                    # for mid in mid_points:
                    #     for m in range(5):
                    #         for n in range(5):
                    #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
                    # cv2.imshow("img", img)
                    # cv2.waitKey(0)

                    dist_arr = []
                    it = 0
                    for mid in mid_points:
                        dist_arr.append([])
                        for mid2 in mid_points:
                            dist = np.sqrt((mid[0] - mid2[0]) ** 2 + (mid[1] - mid2[1]) ** 2)
                            dist_arr[it].append(dist)
                        it += 1
                    dist_arr = np.array(dist_arr).astype(int)
                    dist_arr_classified = dist_arr.copy()
                    dist_arr_inf = np.where(dist_arr == 0, np.inf, dist_arr)
                    for i in range(len(borders) - 1):
                        dist_arr_classified = np.where((borders[i] * min_dist < dist_arr_inf), i,
                                                       dist_arr_classified)
                    dist_arr_classified = borders_2_3_4(dist_arr_classified, dist_arr, min_dist, borders[3],
                                                        borders[4], dir_vect, mid_points)

                    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                                        mid_points)

                    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect,
                                                      mid_points)
                    new_point_found = False
                    if print_logs:
                        print("\nMacierz klas odległości między środkami kafelków: ")
                        print(dist_arr_classified)


            if len(mid_points) == 4:
                # print("2")
                # Możliwe układy kafelków (x - kafelek zidentyfikowany, o - kafelek niezidentyfikowany):
                #
                # o x x     x x o     o o o     o o o
                # o x x LUB x x o LUB x x o LUB o x x
                # o o o     o o o     x x o     o x x

                if 2 not in dist_arr_classified and 3 not in dist_arr_classified and 4 not in dist_arr_classified:
                    if print_logs:
                        print("Znaleziono 4 punkty")
                        print("...")

                    # for mid in mid_points:
                    #     for m in range(5):
                    #         for n in range(5):
                    #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
                    # cv2.imshow("img", img)
                    # cv2.waitKey(0)

                    mid_points = np.array(mid_points[sort_by_y(np.array(mid_points))])
                    mid_points_sorted = []
                    for i in range(0, 4, 2):
                        mids_in_row = mid_points[i:(i + 2)]
                        mids_in_row = np.array(mids_in_row[sort_by_x(np.array(mids_in_row))])
                        mid_points_sorted.append(mids_in_row)

                    mid_points_sorted = np.array(mid_points_sorted)
                    diff_1 = mid_points_sorted[0, 1] - mid_points_sorted[0, 0]
                    diff_2 = mid_points_sorted[1, 1] - mid_points_sorted[1, 0]

                    new_p = [[None, None] for _ in range(2)]
                    new_p[0][0] = mid_points_sorted[0, 0] - diff_1
                    new_p[0][1] = mid_points_sorted[1, 0] - diff_2
                    new_p[1][0] = mid_points_sorted[0, 1] + diff_1
                    new_p[1][1] = mid_points_sorted[1, 1] + diff_2

                    tests_passed = [0 for _ in range(2)]
                    points_correct = []
                    iter = 0
                    rgb_std_sum = [0, 0]
                    for points in new_p:
                        if start_len > 1:
                            char_points0 = char_square_points_from_center(points[0], min_dist)
                        else:
                            char_points0 = char_square_points_from_center(points[0], 0.5 * min_dist)

                        if start_len > 1:
                            char_points1 = char_square_points_from_center(points[1], min_dist)
                        else:
                            char_points1 = char_square_points_from_center(points[1], 0.5 * min_dist)

                        hsv_mean_1, _ = colors_mean_std_minmax_in_circuit(im_HSV, char_points0)
                        _, rgb_std_1 = colors_mean_std_minmax_in_circuit_rgb(img_rgb, char_points0)
                        if print_logs:
                            print(f"\nKandydat na krawędź nr {iter+1}: średnia pikseli dla HSV: {hsv_mean_1}")
                            print(f"Kandydat na krawędź nr {iter+1}: odch. standardowe pikseli dla RGB: {rgb_std_1}")
                        if is_color_correct([hsv_mean_1]):
                            tests_passed[iter] += 1
                        col_uni, std_sum = check_color_uniformity(rgb_std_1)
                        if col_uni:
                            tests_passed[iter] += 1
                        rgb_std_sum[iter] += std_sum

                        hsv_mean_2, _ = colors_mean_std_minmax_in_circuit(im_HSV, char_points1)
                        _, rgb_std_2 = colors_mean_std_minmax_in_circuit_rgb(img_rgb, char_points1)
                        if print_logs:
                            print(f"\nKandydat na krawędź nr {iter+1}: średnia pikseli dla HSV: {hsv_mean_2}")
                            print(f"Kandydat na krawędź nr {iter+1}: odch. standardowe pikseli dla RGB: {rgb_std_2}")
                        if is_color_correct([hsv_mean_2]):
                            tests_passed[iter] += 1
                        col_uni, std_sum = check_color_uniformity(rgb_std_2)
                        if col_uni:
                            tests_passed[iter] += 1
                        rgb_std_sum[iter] += std_sum
                        iter += 1

                    if print_logs:
                        print(f"\nKandydat nr 1 - liczba testów pozytywnych: {tests_passed[0]}/4")
                        print(f"Kandydat nr 2 - liczba testów pozytywnych: {tests_passed[1]}/4")

                    if tests_passed[0] > tests_passed[1]:
                        if print_logs:
                            print("Kafelki 1. wybrano jako krawędź kostki")
                        points_correct.append(new_p[0])
                    elif tests_passed[0] < tests_passed[1]:
                        if print_logs:
                            print("Kafelki 2. wybrano jako krawędź kostki")
                        points_correct.append(new_p[1])
                    else:
                        if print_logs:
                            print("Sumaryczne odch. standardowe kanałów R, G i B kandydata nr 1: ", rgb_std_sum[0])
                            print("Sumaryczne odch. standardowe kanałów R, G i B kandydata nr 2: ", rgb_std_sum[1])
                        if rgb_std_sum[0] < rgb_std_sum[1]:
                            points_correct.append(new_p[0])
                            if print_logs:
                                print("Krawędź 1. wybrano jako krawędź kostki")
                        elif rgb_std_sum[0] > rgb_std_sum[1]:
                            points_correct.append(new_p[1])
                            if print_logs:
                                print("Krawędź 2. wybrano jako krawędź kostki")
                        else:
                            raise Exception("Rekonstrukcja niejednoznaczna")

                    if print_logs:
                        print("Znalezione punkty: ", points_correct)

                    mid_points = np.vstack((mid_points, points_correct[0]))

                    # for mid in mid_points:
                    #     for m in range(5):
                    #         for n in range(5):
                    #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
                    # cv2.imshow("img", img)
                    # cv2.waitKey(0)

                    dist_arr = []
                    it = 0
                    for mid in mid_points:
                        dist_arr.append([])
                        for mid2 in mid_points:
                            dist = np.sqrt((mid[0] - mid2[0]) ** 2 + (mid[1] - mid2[1]) ** 2)
                            dist_arr[it].append(dist)
                        it += 1
                    dist_arr = np.array(dist_arr).astype(int)
                    dist_arr_classified = dist_arr.copy()
                    dist_arr_inf = np.where(dist_arr == 0, np.inf, dist_arr)
                    for i in range(len(borders) - 1):
                        dist_arr_classified = np.where((borders[i] * min_dist < dist_arr_inf), i,
                                                       dist_arr_classified)
                    dist_arr_classified = borders_2_3_4(dist_arr_classified, dist_arr, min_dist, borders[3],
                                                        borders[4], dir_vect, mid_points)
                    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                                        mid_points)
                    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect,
                                                      mid_points)
                    if print_logs:
                        print("\nMacierz klas odległości między środkami kafelków: ")
                        print(dist_arr_classified)


            if len(mid_points) == 6:
                # print("3")
                # Możliwe układy kafelków (x - kafelek zidentyfikowany, o - kafelek niezidentyfikowany):
                #
                # o x x     o o o     x x o     x x x
                # o x x LUB x x x LUB x x o LUB x x x
                # o x x     x x x     x x o     o o o)

                if 4 not in dist_arr_classified and (np.sum((dist_arr_classified == 2).astype('int')) == 4) and (np.sum((dist_arr_classified == 3).astype('int')) == 4):
                    reconstruction_not_clear = True
                    rec_iter = 0
                    while reconstruction_not_clear:
                        if print_logs:
                            print("\nZnaleziono 6 punktów")
                            print("...")
                            print(mid_points)

                        opposite_tiles = np.argwhere(dist_arr_classified == 2)
                        opposite_tiles = np.unique(np.sort(opposite_tiles, axis=1), axis=0)
                        neighbors = np.unique(np.argwhere(dist_arr_classified[opposite_tiles[0, 0], :] == 0))
                        if print_logs:
                            print("Przeciwległe środki: ", opposite_tiles)
                            print("Sąsiednie środki (wzdłuż dłuższej krawędzi): ", neighbors)
                        first = None
                        for n in neighbors:
                            if n in opposite_tiles[1]:
                                first = n

                        next_to_tiles = [[opposite_tiles[0, 0], first], [opposite_tiles[0, 1],
                                                                         np.setdiff1d(opposite_tiles[1], first)[0]]]
                        next_to_tiles = np.array(next_to_tiles).astype(int)
                        if print_logs:
                            print("Sąsiednie środki (we właściwej kolejności): ", next_to_tiles)
                        mp = mid_points[next_to_tiles]
                        diff = []
                        for layer in mp:
                            if rec_iter <= 5:
                                diff_act = (layer[1] - layer[0]) + (((layer[1] - layer[0]) * 0.15 * rec_iter).astype('int'))
                            else:
                                diff_act = (layer[1] - layer[0]) - (((layer[1] - layer[0]) * 0.15 * rec_iter).astype('int'))
                            diff.append(diff_act)

                        mp = np.reshape(mp, (4, 2))
                        new1_p1 = mp[0] - diff[0]
                        new1_p3 = mp[2] - diff[1]
                        new1_p2 = half_point(new1_p1, new1_p3)
                        new2_p1 = mp[1] + diff[0]
                        new2_p3 = mp[3] + diff[1]
                        new2_p2 = half_point(new2_p1, new2_p3)
                        new_p1 = np.array([new1_p1, new1_p2, new1_p3])
                        if print_logs:
                            print("\nKandydat na krawędź nr 1: \n", new_p1)
                        new_p2 = np.array([new2_p1, new2_p2, new2_p3])
                        if print_logs:
                            print("\nKandydat na krawędź nr 2: \n", new_p2)

                        tests_passed_p1 = 0
                        rgb_std_sum_1 = 0
                        all_colors_correct_1 = 0
                        for points in new_p1:
                            if start_len > 1:
                                char_points = char_square_points_from_center(points, min_dist)
                            else:
                                char_points = char_square_points_from_center(points, 0.5 * min_dist)

                            # --------- Kod pomocniczy do wyrysowania konturu wewnętrznego do ----------
                            # -------------- weryfikacji jego położenia na kafelku kostki --------------
                            # print("cont 1: ", np.array([[m.tolist() for m in char_points[1:]]]))
                            # draw_contour(img_rgb, np.array([[m.tolist() for m in char_points[1:]]]))

                            hsv_mean, _ = colors_mean_std_minmax_in_circuit(im_HSV, char_points[1:])
                            _, rgb_std = colors_mean_std_minmax_in_circuit_rgb(img_rgb, char_points[1:])
                            if print_logs:
                                print("\nŚrednia pikseli dla HSV (dla kandydata 1): ", hsv_mean)
                                print("Odch. standardowe pikseli dla RGB (dla kandydata 1): ", rgb_std)

                            if is_color_correct([hsv_mean]):
                                tests_passed_p1 += 1
                                all_colors_correct_1 += 1
                            col_uni, std_sum = check_color_uniformity(rgb_std)
                            if col_uni:
                                tests_passed_p1 += 1
                            rgb_std_sum_1 += std_sum

                        tests_passed_p2 = 0
                        rgb_std_sum_2 = 0
                        all_colors_correct_2 = 0
                        for points in new_p2:
                            if start_len > 1:
                                char_points = char_square_points_from_center(points, min_dist)
                            else:
                                char_points = char_square_points_from_center(points, min_dist)

                            # --------- Kod pomocniczy do wyrysowania konturu wewnętrznego do ----------
                            # -------------- weryfikacji jego położenia na kafelku kostki --------------
                            # print("cont 2: ", np.array([[m.tolist() for m in char_points[1:]]]))
                            # draw_contour(img_rgb, np.array([[m.tolist() for m in char_points[1:]]]))

                            hsv_mean, _ = colors_mean_std_minmax_in_circuit(im_HSV, char_points[1:])
                            _, rgb_std = colors_mean_std_minmax_in_circuit_rgb(img_rgb, char_points[1:])
                            if print_logs:
                                print("\nŚrednia pikseli dla HSV (dla kandydata 2):", hsv_mean)
                                print("Odch. standardowe pikseli dla HSV (dla kandydata 2):", rgb_std)

                            if is_color_correct([hsv_mean]):
                                tests_passed_p2 += 1
                                all_colors_correct_2 += 1
                            col_uni, std_sum = check_color_uniformity(rgb_std)
                            if col_uni:
                                tests_passed_p2 += 1
                            rgb_std_sum_2 += std_sum

                        if print_logs:
                            print(f"\nKandydat nr 1 - liczba testów pozytywnych: {tests_passed_p1}/6")
                            print(f"Kandydat nr 2 - liczba testów pozytywnych: {tests_passed_p2}/6")

                        if tests_passed_p1 > tests_passed_p2 and (all_colors_correct_1 >= 2):
                            reconstruction_not_clear = False
                            if print_logs:
                                print("Krawędź 1. wybrano jako krawędź kostki")
                            mid_points = np.vstack((mid_points, new_p1))
                        elif tests_passed_p1 < tests_passed_p2 and (all_colors_correct_2 >= 2):
                            reconstruction_not_clear = False
                            if print_logs:
                                print("Krawędź 2. wybrano jako krawędź kostki")
                            mid_points = np.vstack((mid_points, new_p2))
                        else:
                            if print_logs:
                                print("Sumaryczne odch. standardowe kanałów R, G i B kandydata nr 1: ", rgb_std_sum_1)
                                print("Sumaryczne odch. standardowe kanałów R, G i B kandydata nr 2: ", rgb_std_sum_2)
                            if rgb_std_sum_1 > 140 and rgb_std_sum_2 > 140:
                                if rec_iter > 10:
                                    raise Exception("Rekostrukcja niejednoznaczna")
                            else:
                                if rgb_std_sum_1 < rgb_std_sum_2 and (all_colors_correct_1 >= 2):
                                    mid_points = np.vstack((mid_points, new_p1))
                                    if print_logs:
                                        print("Krawędź 1. wybrano jako krawędź kostki")
                                    reconstruction_not_clear = False
                                elif rgb_std_sum_1 > rgb_std_sum_2 and (all_colors_correct_2 >= 2):
                                    mid_points = np.vstack((mid_points, new_p2))
                                    if print_logs:
                                        print("Krawędź 2. wybrano jako krawędź kostki")
                                    reconstruction_not_clear = False
                                elif rgb_std_sum_1 == rgb_std_sum_2 and rec_iter > 10:
                                    raise Exception("Rekonstrukcja niejednoznaczna")
                        rec_iter += 1

                        # for mid in mid_points:
                        #     for m in range(5):
                        #         for n in range(5):
                        #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
                        # cv2.imshow("img", img)
                        # cv2.waitKey(0)

                        return mid_points


        new_points = np.unique(np.array(new_points), axis=0)
        if new_points is None or ((isinstance(new_points, List)) or (isinstance(new_points, np.ndarray)) and len(new_points) == 0):
            continue
        new_points_reduced = np.unique(np.array(new_points), axis=0).tolist()
        new_points_reduced_copy = new_points_reduced.copy()

        for i in range(len(new_points)):
            for j in range(len(new_points)):
                if j > i:
                    el1 = new_points_reduced_copy[i]
                    el2 = new_points_reduced_copy[j]
                    if np.sqrt((el1[0] - el2[0])**2 + (el1[1] - el2[1])**2) < find_radius and el2 in new_points_reduced:
                        new_points_reduced.remove(el2)

        added_rows = []
        new_points_reduced = np.array(new_points_reduced)
        min_ij = len(mid_points)
        mid_points = np.vstack((mid_points, new_points_reduced))

        # for mid in mid_points:
        #     for m in range(5):
        #         for n in range(5):
        #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
        # cv2.imshow("img", img)
        # cv2.waitKey(0)

        for i in range(len(new_points_reduced)):
            new_mid = new_points_reduced[i]
            added_rows.append([])
            for old_mid in mid_points:
                dist = np.sqrt((new_mid[0] - old_mid[0])**2 + (new_mid[1] - old_mid[1])**2)
                added_rows[i].append(int(dist))

        added_rows = np.array(added_rows)
        added_rows_classified = added_rows.copy()
        added_rows_inf = np.where(added_rows_classified == 0, np.inf, added_rows_classified)

        for i in range(len(borders) - 1):
            added_rows_classified = np.where((borders[i] * min_dist < added_rows_inf), i, added_rows_classified)

        dist_arr = np.vstack((dist_arr, added_rows[:, :(len(mid_points) - len(new_points_reduced))]))
        dist_arr = np.hstack((dist_arr, added_rows.T))

        if print_logs:
            print("\nMacierz odległości między środkami kafelków (w px) - zaktualizowana:")
            print(dist_arr)
        dist_arr_classified = np.vstack((dist_arr_classified,
                                         added_rows_classified[:, :(len(mid_points)-len(new_points_reduced))]))
        dist_arr_classified = np.hstack((dist_arr_classified, added_rows_classified.T))
        dist_arr_classified = borders_2_3_4(dist_arr_classified, dist_arr, min_dist, borders[3], borders[4], dir_vect,
                                            mid_points)
        dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                            mid_points)
        dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect, mid_points)
        if print_logs:
            print("\nMacierz klas odległości między środkami kafelków - zaktualizowana:")
            print(dist_arr_classified)

        iter += 1

    return mid_points


def rubik_segmentation(img_hsv):
    H = img_hsv[:, :, 0]
    S = img_hsv[:, :, 1]
    V = img_hsv[:, :, 2]

    mask_white = (S < 72) & (V > 135)
    mask_red = (H > 165) & (S > 100) & (V > 100)
    mask_orange = (H >= 0) & (H < 21) & (S > 58) & (V > 100)
    mask_yellow = (H >= 21) & (H < 40) & (S > 65) & (V > 100)
    mask_green = (H >= 40) & (H < 85) & (S > 80) & (V > 60)
    mask_blue = (H >= 90) & (H < 130) & (S > 100) & (V > 60)

    img_out = np.zeros_like(img_hsv)

    img_out[mask_white] = TileColor.WHITE.value[::-1]
    img_out[mask_red] = TileColor.RED.value[::-1]
    img_out[mask_orange] = TileColor.ORANGE.value[::-1]
    img_out[mask_yellow] = TileColor.YELLOW.value[::-1]
    img_out[mask_green] = TileColor.GREEN.value[::-1]
    img_out[mask_blue] = TileColor.BLUE.value[::-1]

    return img_out


# def mark_rubik_colors(img_seg, colors_except):
#     img_gray = cv2.cvtColor(img_seg, cv2.COLOR_BGR2GRAY)
#     for color in colors_except:
#         img_seg[color.value] = [0, 0, 0]


# FUNKCJA systemu wizyjnego (pełny potok: obraz z kamery -> układ kafelków kostki zapisany jako lista list/macierz)
def detect_wall(file_path_or_img, wall_deg=0, roi=None, print_logs=False):
    # ----------- Wstępne przetwarzanie obrazu -----------
    if isinstance(file_path_or_img, str):
        im = cv2.imread(file_path_or_img)
    elif isinstance(file_path_or_img, np.ndarray):
        im = file_path_or_img
    else:
        raise TypeError("Niepoprawny typ argumentu 1.: Akceptowane typy to string (ścieżka do pliku z obrazem) "
                        "lub numpy.ndarray (obraz)")

    im_size = 360

    if isinstance(roi, List):
        if len(roi) == 4:
            y_start, y_end = roi[:2]
            x_start, x_end = roi[2:]
            if y_start < y_end and x_start < x_end:
                h, w, _ = im.shape
                im = im[int(h * y_start):int(h * y_end), int(w * x_start):int(w * x_end)]

    im = cv2.resize(im, [im_size, int(im_size * (im.shape[0]/im.shape[1]))])

    im_bgr_gauss = cv2.GaussianBlur(im, (11, 11), 0)
    im_HSV = cv2.cvtColor(im_bgr_gauss, cv2.COLOR_BGR2HSV)

    img_tiles_found = im.copy()
    img_tiles_mids_all = im.copy()
    img_colors_detected = im.copy()

    gray_img = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    bg_illumination = cv2.GaussianBlur(gray_img, (75, 75), 0)
    normalized = cv2.divide(gray_img, bg_illumination, scale=255)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
    clahe_img = clahe.apply(normalized)

    kernel_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(clahe_img, cv2.MORPH_BLACKHAT, kernel_bh)
    blackhat_norm = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, thresh_bh = cv2.threshold(blackhat_norm, 32, 255, cv2.THRESH_BINARY)

    opened_bh = cv2.morphologyEx(
        thresh_bh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )

    lines = cv2.HoughLinesP(
        opened_bh,
        rho=1,
        theta=np.pi / 180,
        threshold=90,
        minLineLength=90,
        maxLineGap=38,
    )

    hough = np.zeros_like(opened_bh)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line
            ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Linia pionowa: ok. -90 lub 90 stopni
            # LInia pozioma: ok. 0 stopni
            if ang < 0:
                ang += 180

            tol = 15
            is_horizontal = (ang < tol) or (ang > (180 - tol))
            is_vertical = (abs(ang - 90) < tol)

            if is_horizontal or is_vertical:
                cv2.line(hough, (x1, y1), (x2, y2), 255, 2)

    dist_transform = cv2.distanceTransform(hough, cv2.DIST_L2, 5)
    _, thick_lines = cv2.threshold(dist_transform, 2.5, 255, cv2.THRESH_BINARY)

    thick_lines = thick_lines.astype(np.uint8)

    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (48, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 48))

    closed_h = cv2.morphologyEx(thick_lines, cv2.MORPH_CLOSE, kernel_h)
    closed_v = cv2.morphologyEx(thick_lines, cv2.MORPH_CLOSE, kernel_v)

    grid_closed = cv2.bitwise_or(closed_h, closed_v)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grid_final = cv2.dilate(grid_closed, kernel, iterations=1)

    # --------------------- WYŚWIETLENIE ETAPÓW PRZETWARZANIA ----------------------------
    # cv2.imshow("Obraz oryginalny - krok 1.", im)
    # cv2.imshow("Obraz w odcieniach szarości - krok 2.", gray_img)
    # cv2.imshow("Normalizacja do zakresu (0, 255) - krok 3.", normalized)
    # cv2.imshow("CLAHE - krok 4.", clahe_img)
    # cv2.imshow("Blackhat - krok 5.", blackhat_norm)
    # cv2.imshow("Blackhat po binaryzacji - krok 6.", thresh_bh)
    # cv2.imshow("Otwarcie morfologiczne po blackhat - krok 7.", opened_bh)
    # cv2.imshow("Transformacja Hougha - krok 8.", hough)
    # cv2.imshow("Transformata odległościowa - krok 9.", thick_lines)
    # cv2.imshow("Zamknięcie morfologiczne z podłużnym jądrem - krok 10.", grid_closed)
    # cv2.imshow("Dylatacja i obraz końcowy: - krok 11.", grid_final)
    # cv2.waitKey(0)

    contours, _ = cv2.findContours(grid_final, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    # ---------- Fragment do wyrysowania wszystkich konturów -----------------
    # for c in contours:
    #     draw_contour(img_tiles_found, c, color=[80, 80, 80], thickness=2)
    #     cv2.imshow("Wszystkie kontury: ", img_tiles_found)
    #     cv2.waitKey(1000)
    cv2.waitKey(0)

    perimeter_list = []
    for i in range(len(contours)):
        perimeter = cv2.arcLength(contours[i], False)
        perimeter_list.append((i, perimeter))

    # ----------- Poszukiwanie konturów kwadratowych -----------
    repeat_num = 1
    min_correct_squares_num = 7
    max_correct_squares_num = 9
    max_repeat_num = 8
    prev_calcs = []
    square_approxes_final = []
    contour_approxes = []
    contours_idxs = []
    while True:
        squares_detected = []
        false_squares = []
        cont_i = 0
        for cont in perimeter_list:
            flag = False
            if repeat_num == 1:
                contour_approx = cv2.approxPolyDP(contours[cont[0]], 0.05 * cont[1], False)
                if len(contour_approx) < 4 or len(contour_approx) > 7:
                    false_squares.append(cont[0])
                    flag = True
                    prev_calcs.append([False, False, None])
                if not flag:
                    contour_approx = extract_square(contour_approx)
                    contour_approxes.append(contour_approx)
                else:
                    contour_approxes.append(None)
            else:
                contour_approx = contour_approxes[cont_i]
                if contour_approx is None:
                    flag = True
            if not flag:
                if repeat_num == 1:
                    is_square, cond, edge_diffs = check_square_and_color(contour_approx, im_HSV, im_bgr_gauss, 0.1 * repeat_num, calculations_known=False, print_log=print_logs, draw_img=True, img_to_draw=img_tiles_found)
                    prev_calcs.append([is_square, cond, edge_diffs])
                else:
                    _, bc, pc = prev_calcs[cont_i]
                    is_square, _, _ = check_square_and_color(contour_approx, im_HSV, im_bgr_gauss, 0.1 * repeat_num, calculations_known=True, basic_conditions=bc, prev_calcs=pc, print_log=print_logs, draw_img=True, img_to_draw=img_tiles_found)
                contour_approx = contour_approx.reshape(len(contour_approx), 2)
                if is_square:
                    squares_detected.append(contour_approx)
                    contours_idxs.append(cont_i)
                else:
                    false_squares.append(cont[0])
            cont_i += 1
        if max_correct_squares_num >= len(squares_detected) >= min_correct_squares_num or repeat_num >= max_repeat_num:
            if print_logs:
                print("\nLiczba powtórzeń: ", repeat_num)
            square_approxes_final.extend(squares_detected)
            break
        repeat_num += 1

    if contours_idxs is None:
        repeat_num = 1
        min_correct_squares_num = 7
        max_correct_squares_num = 9
        max_repeat_num = 8
        prev_calcs = []
        square_approxes_final = []
        contour_approxes = []
        contours_idxs = []
        while True:
            squares_detected = []
            false_squares = []
            cont_i = 0
            for cont in perimeter_list:
                flag = False
                if repeat_num == 1:
                    contour_approx = cv2.approxPolyDP(contours[cont[0]], 0.05 * cont[1], False)
                    if len(contour_approx) < 4 or len(contour_approx) > 7:
                        false_squares.append(cont[0])
                        flag = True
                        prev_calcs.append([False, False, None])
                    if not flag:
                        contour_approx = extract_square(contour_approx)
                        contour_approxes.append(contour_approx)
                    else:
                        contour_approxes.append(None)
                else:
                    contour_approx = contour_approxes[cont_i]
                    if contour_approx is None:
                        flag = True
                if not flag:
                    if repeat_num == 1:
                        is_square, cond, edge_diffs = check_square_and_color(contour_approx, im_HSV, im_bgr_gauss,
                                                                             0.1 * repeat_num, calculations_known=False,
                                                                             print_log=print_logs, draw_img=True,
                                                                             img_to_draw=img_tiles_found)
                        prev_calcs.append([is_square, cond, edge_diffs])
                    else:
                        _, bc, pc = prev_calcs[cont_i]
                        is_square, _, _ = check_square_and_color(contour_approx, im_HSV, im_bgr_gauss, 0.1 * repeat_num,
                                                                 calculations_known=True, basic_conditions=bc,
                                                                 prev_calcs=pc, print_log=print_logs, draw_img=True,
                                                                 img_to_draw=img_tiles_found)
                    contour_approx = contour_approx.reshape(len(contour_approx), 2)
                    if is_square:
                        squares_detected.append(contour_approx)
                        contours_idxs.append(cont_i)
                    else:
                        false_squares.append(cont[0])
                cont_i += 1
            if max_correct_squares_num >= len(
                    squares_detected) >= min_correct_squares_num or repeat_num >= max_repeat_num:
                if print_logs:
                    print("\nLiczba powtórzeń: ", repeat_num)
                square_approxes_final.extend(squares_detected)
                break
            repeat_num += 1

    contours_idxs = np.unique(contours_idxs)
    perimeter_list_act = np.array(perimeter_list)
    perimeter_list_act = perimeter_list_act[contours_idxs, :]

    tile_len = 0
    for tile_nodes in square_approxes_final:
        tile_len += tile_length_approx(tile_nodes)

    tile_len /= len(square_approxes_final)

    contours_to_remove = perimeter_list_act[perimeter_list_act[:, 1] < 3 * tile_len]
    contours_to_remove = contours_to_remove[:, 0].astype('int')
    contours_to_remove_mask = np.isin(contours_idxs, contours_to_remove)
    contours_idxs_to_remove = np.where(contours_to_remove_mask)
    if len(square_approxes_final) > 1:
        for idx in contours_idxs_to_remove[0]:
            square_approxes_final.pop(idx)

    tile_len = 0
    prev_mids = []
    for tile_nodes in square_approxes_final:
        prev_mids.append(char_square_points(tile_nodes, only_mid=True))
        tile_len += tile_length_approx(tile_nodes)

    tile_len /= len(prev_mids)

    if print_logs:
        print("Lista środków (po modyfikacjach): ")
        print(prev_mids)

    if prev_mids is None:
        raise Exception("Nie wykryto kafelków")
    if len(prev_mids) == 0:
        raise Exception("Nie wykryto kafelków")

    if print_logs:
        print("\nWspółrzędne wierzchołków wykrytych kafelków: ")
        it = 1
        for sqa in square_approxes_final:
            draw_square(img_tiles_found, sqa)
            print(f"Wierzchołki {it}: {sqa}")
            it += 1

        cv2.imshow("Kafelki - wykryte kontury", img_tiles_found)

    # for mid in prev_mids:
    #     for m in range(5):
    #         for n in range(5):
    #             img_tiles_found[mid[1] + m, mid[0] + n] = [127, 127, 127]
    # cv2.imshow("img", img_tiles_found)
    # cv2.waitKey(0)

    print("sqf: ", square_approxes_final)
    all_mids = recover_lost_squares(prev_mids, square_approxes_final, img_tiles_mids_all, im_HSV, im_bgr_gauss, tile_len, print_logs=print_logs)

    if len(all_mids) != 9:
        raise Exception(f"Niepoprawna liczba wykrytych kafelków: {len(all_mids)}")

    all_mids = all_mids[sort_by_y(all_mids)]
    all_mids_sorted = []
    for i in range(0, 9, 3):
        mids_in_row = all_mids[i:(i+3)]
        mids_in_row = mids_in_row[sort_by_x(mids_in_row)]
        all_mids_sorted.extend(mids_in_row)
    if print_logs:
        print("\nZnalezione środki wszystkich kafelków: ")
        for mid in all_mids_sorted:
            print(mid)

    char_points = []
    for mid in all_mids_sorted:
        char_points.append(char_square_points_from_center(mid, tile_len))

    HSV_mean = colors_mean_in_squares(im_HSV, char_points, 5)

    wall_colors = []
    tile_colors = []
    if print_logs:
        print("\nBarwy kafelków w przestrzeni HSV i wykryty kolor:")
    i = 0

    # for mid in all_mids_sorted:
    #     for m in range(5):
    #         for n in range(5):
    #             img_tiles_found[mid[1] + m, mid[0] + n] = [127, 127, 127]
    # cv2.imshow("img", img_tiles_found)
    # cv2.waitKey(0)

    while i < len(HSV_mean):
        HSV = HSV_mean[i]
        H, S, V = HSV
        if S < 72 and V > 135:
            col = TileColor.WHITE
        elif H > 165 and S > 100 and V > 100:
            col = TileColor.RED
        elif 0 <= H < 21 and S > 58 and V > 100:
            col = TileColor.ORANGE
        elif 21 <= H < 40 and S > 65 and V > 100:
            col = TileColor.YELLOW
        elif 40 <= H < 85 and S > 80 and V > 60:
            col = TileColor.GREEN
        elif 90 <= H < 130 and S > 100 and V > 60:
            col = TileColor.BLUE
        else:
            if print_logs:
                print(f"Niepoprawnie zidentyfikowany kolor: H={H}, S={S}, V={V}; Próba identyfikacji barwy dla nowej grupy pikseli: ")
            k = 0.8
            col_corr = False
            col = None
            while k > 0 and not col_corr:
                new_char_points = [char_square_points_from_center(all_mids_sorted[i], tile_len * k)]
                col_mean  = colors_mean_in_squares(im_HSV, new_char_points, k_size=5)

                col_corr = is_color_in_range(col_mean)
                if col_corr:
                    HSV_mean[i] = col_mean[0].astype(np.int16)
                    i -= 1
                else:
                    k -= 0.2
            if k <= 0:
                raise Exception("Kolor nie mieści się w progach")
        tile_colors.append(col)
        if i == 4:
            wall_colors.append(col)
        i += 1

    if print_logs:
        print("Lista kolorów: ", tile_colors)
    for i in range(len(HSV_mean)):
        HSV = HSV_mean[i]
        tile_c = tile_colors[i]
        if print_logs:
            print(f"{HSV},      {tile_c}")

    for i in range(len(tile_colors)):
        tile_c = tile_colors[i]
        if tile_c == TileColor.WHITE:
            letter = "W"
        elif tile_c == TileColor.GREEN:
            letter = "G"
        elif tile_c == TileColor.RED:
            letter = "R"
        elif tile_c == TileColor.BLUE:
            letter = "B"
        elif tile_c == TileColor.ORANGE:
            letter = "O"
        elif tile_c == TileColor.YELLOW:
            letter = "Y"
        else:
            letter = "?"
        cv2.putText(img_colors_detected, letter, (int(char_points[i][0][0] - 10), int(char_points[i][0][1] + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 0, 0], 2)

    if print_logs:
        cv2.imshow("Kafelki - centra", img_tiles_mids_all)
        cv2.imshow("Kafelki - barwy", img_colors_detected)

    tile_colors = rotate_wall(tile_colors, wall_deg)
    return tile_colors


def scan_wall_with_cam(pipeline, walls_scanned, wall_deg_list):
    global glob_tiles_list

    start_time = time.time()
    act_time = time.time()
    max_try_time = 30

    for _ in range(5):
        pipeline.wait_for_frames()

    while (act_time - start_time) < max_try_time:
        frames = pipeline.wait_for_frames()
        col_frame = frames.get_color_frame()
        if not col_frame or col_frame is None:
            print("Błąd frames.get_color_frame()")
            return False

        # Konwersja klatki wideo na format macierzy Numpy
        frame = np.asanyarray(col_frame.get_data())

        y_up_offset = 170
        y_down_offset = -50
        x_left_offset = 60
        x_right_offset = 120
        zoom = 4.0

        h, w, _ = frame.shape
        start_y, end_y = int(h / 2 - y_up_offset), int(h / 2 + y_down_offset)
        start_x, end_x = int(w / 2 - x_left_offset), int(w / 2 + x_right_offset)

        frame_cut = frame[start_y:end_y, start_x:end_x]
        frame_detailed = cv2.resize(frame_cut, (0, 0), fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

        temp_file_name = f"cam_images/wall_{walls_scanned}.jpg"
        cv2.imwrite(temp_file_name, frame_detailed)
        print(f"Analiza ścianki nr: {walls_scanned}")

        cv2.imshow("Obraz z kamery: ", frame_detailed)
        cv2.waitKey(1)
        try:
            colors = detect_wall(frame_detailed, wall_deg=wall_deg_list[walls_scanned])
            print(f"Zeskanowano ściankę nr: {walls_scanned}\n")
            glob_tiles_list.append(colors)
            return True
        except Exception as e:
            print(f"Błąd analizy: {e}\n")
        act_time = time.time()
    print("Maksymalny czas dostępny na skanowanie upłynął")
    return False


def test_imgs(imgs_nr, roi=None, en_logs=True):
    roi1 = None
    roi2 = None
    if roi is None:
        roi1 = [0.35, 0.7, 0.54, 0.8]
        roi2 = [0.15, 0.7, 0.44, 0.8]
    wall_list = []
    tests_passed = 0

    try:
        for i in range(imgs_nr):
            if i < 10:
                wall_list.append(detect_wall(f"cam_images/wall_{11+i}.jpg", 0, roi=roi1, print_logs=en_logs))
            else:
                wall_list.append(detect_wall(f"cam_images/wall_{11+i}.jpg", 0, roi=roi2, print_logs=en_logs))
            tests_passed += 1
            cv2.waitKey(1)
            print(f"Test nr {i+1}: ", wall_list[i])
            if None in wall_list[i]:
                print("Kolor niewykryty poprawnie")
        print("TEST OK")
    except Exception as e:
        print("TEST BŁĄD !!! :", e)

    print(f"Testów zdanych {tests_passed}/{imgs_nr}")


# ------------- Kod do testów dla każdej ścianki z osobna ------------
# 8.2
# 9
# 12
# 13

img_nr = 8
# tc = detect_wall(f'photos/{img_nr}/image0.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image1.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image2.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image3.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image4.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image5.jpeg', 3, print_logs=True)

# w0 = detect_wall("cam_images/wall_0.jpg", 0, roi=[0.05, 1, 0.34, 1], print_logs=True)
# cv2.waitKey(0)

# time_start = time.time()
# i1 = detect_wall("cam_images/wall_11.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i2 = detect_wall("cam_images/wall_12.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i3 = detect_wall("cam_images/wall_13.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i4 = detect_wall("cam_images/wall_14.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i5 = detect_wall("cam_images/wall_15.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i6 = detect_wall("cam_images/wall_16.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i7 = detect_wall("cam_images/wall_17.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i8 = detect_wall("cam_images/wall_18.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i9 = detect_wall("cam_images/wall_19.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# i10 = detect_wall("cam_images/wall_20.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=True)
# time_end = time.time()
# print("Czas: ", time_end - time_start)
#
# i1 = detect_wall("cam_images/wall_21.jpg", 0, roi=[0.15, 0.7, 0.44, 0.8], print_logs=True)
# i2 = detect_wall("cam_images/wall_22.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i3 = detect_wall("cam_images/wall_23.jpg", 0, roi=[0.15, 0.7, 0.44, 0.8], print_logs=True)
# i4 = detect_wall("cam_images/wall_24.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i5 = detect_wall("cam_images/wall_25.jpg", 0, roi=[0.15, 0.7, 0.44, 0.8], print_logs=True)
# i6 = detect_wall("cam_images/wall_26.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i7 = detect_wall("cam_images/wall_27.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i8 = detect_wall("cam_images/wall_28.jpg", 0, roi=[0, 0.7, 0.44, 0.75], print_logs=True)
# i9 = detect_wall("cam_images/wall_20.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i10 = detect_wall("cam_images/wall_30.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# #
# cv2.imshow("11", i1)
# cv2.imshow("12", i2)
# cv2.imshow("13", i3)
# cv2.imshow("14", i4)
# cv2.imshow("15", i5)
# cv2.imshow("16", i6)
# cv2.imshow("17", i7)
# cv2.imshow("18", i8)
# cv2.imshow("19", i9)
# cv2.imshow("20", i10)
#
# win = disp_all_imgs_in_window([i1, i2, i3, i4, i5, i6, i7, i8, i9, i10])
#
# cv2.imshow("All", win)

# test_imgs(10, en_logs=False)
# cv2.waitKey(0)
# print("\nKolory kafelków: ", tc)

roi_dict = {0: [0.1, 0.8, 0.14, 0.9],
            1: [0.5, 0.75, 0.4, 0.6],
            2: [0.1, 0.8, 0.14, 0.9],
            4: [0.3, 0.9, 0.4, 0.8],
            5: [0.1, 0.8, 0.14, 0.9],
            10: [0.3, 0.9, 0.4, 0.8],
            11: [0.1, 0.8, 0.14, 0.9],
            13: [0.3, 0.9, 0.4, 0.8],
            14: [0.1, 0.8, 0.14, 0.9],
            17: [0.3, 0.9, 0.4, 0.8],
            18: [0.1, 0.8, 0.14, 0.9],
            20: [0.3, 0.9, 0.4, 0.8],
            21: [0.1, 0.8, 0.14, 0.9],
            23: [0.3, 0.9, 0.4, 0.8],
            24: [0.1, 0.8, 0.14, 0.9],
            26: [0.3, 0.9, 0.4, 0.8],
            27: [0.1, 0.8, 0.14, 0.9],
            30: [0.3, 0.9, 0.4, 0.8],
            32: [0.1, 0.8, 0.14, 0.9],
            34: [0, 0.6, 0.14, 0.9],
            35: [0.3, 0.9, 0.4, 0.8],
            36: [0.1, 0.8, 0.14, 0.9],
            37: [0.1, 0.7, 0.4, 0.8],
            38: [0.1, 0.8, 0.14, 0.9],
            49: [0.1, 0.7, 0.4, 0.8],
            50: [0.1, 0.8, 0.14, 0.9],
            54: [0.1, 0.7, 0.4, 0.8],
            55: [0.1, 0.8, 0.14, 0.9],
            58: [0, 0.7, 0.4, 0.8],
            59: [0.1, 0.8, 0.14, 0.9],
            61: [0.1, 0.7, 0.4, 0.8],
            62: [0.1, 0.8, 0.14, 0.9],
            66: [0, 0.6, 0.14, 0.9],
            77: [0.1, 0.8, 0.14, 0.9],
            93: [0, 0.6, 0.14, 0.9],
            94: [0.1, 0.8, 0.14, 0.9],
            120: [0, 0.6, 0.14, 0.9],
            136: [0.1, 0.8, 0.14, 0.9],
            187: [0.4, 0.9, 0.4, 0.7],
            189: [0.3, 0.7, 0.4, 0.7],
            190: [0.1, 0.8, 0.14, 0.9],
            214: [0.3, 0.7, 0.4, 0.7],
            220: [0.4, 0.9, 0.4, 0.7],
            223: [0.6, 0.9, 0.4, 0.7],
            224: [0.4, 0.9, 0.4, 0.7],
            249: [0.3, 0.7, 0.4, 0.7],
            252: [0.4, 0.8, 0.4, 0.7],
            253: [0.4, 0.9, 0.4, 0.7],
            262: [0, 1, 0, 1]}

# j_min = 302
#
# for i in range(406):
#     if i >= j_min:
#         if i in roi_dict.keys():
#             roi = roi_dict[i]
#         else:
#             keys = np.array([k for k, v in roi_dict.items()])
#             keys_lower = keys[keys < i]
#             roi = roi_dict[keys_lower[-1]]
#         i1 = detect_wall(f"../all_photos/{i}.jpg", 0, roi=roi, print_logs=True)


