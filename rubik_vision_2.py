import random

import cv2.datasets
import numpy as np
import cv2.ximgproc

from skimage.segmentation import felzenszwalb
from skimage.color import label2rgb
from skimage.measure import regionprops

from scipy.stats import circstd

from tile_color import TileColor

import time
import json
import joblib
from typing import List


glob_tiles_list = []
cube_points = []
COLORS_KNN_MODEL = joblib.load('color_classifier.pkl')


# FUNKCJA sortująca punkty po współrzędnej x-owej
def sort_by_x(points):
    return np.argsort(points[:, 0], kind='stable')


# FUNKCJA sortująca punkty po współrzędnej y-owej
def sort_by_y(points):
    return np.argsort(points[:, 1], kind='stable')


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


# FUNKCJA umożliwiająca narysowanie kwadratowego konturu
def draw_square(img, vertices, color=None, thickness=1):
    if color is None:
        color = [0, 0, 0]
    for sq_num in range(4):
        cv2.line(img, vertices[sq_num % 4], vertices[(sq_num+1) % 4], color, thickness)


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


# FUNKCJA służąca do wyznaczenia średniej i odchylenia standardowego składowych pikseli wzdłuż konturu dla późniejszej
# analizy tego konturu pod kątem jego przynależności do zbioru konturów kafelków kostki
def colors_mean_std_in_circuit(img, nodes):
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
def colors_mean_std_in_circuit_rgb(img, nodes):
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


def check_color_uniformity(col_std, r_std_max=14, g_std_max=14, b_std_max=14):
    r_std, g_std, b_std = col_std
    std_sum = r_std + g_std + b_std
    return r_std < r_std_max and g_std < g_std_max and b_std < b_std_max, std_sum


def check_color_uniformity_lab(col_std, l_std_max=14, a_std_max=14, b_std_max=14):
    l_std, a_std, b_std = col_std
    std_sum = l_std + a_std + b_std
    return l_std < l_std_max and a_std < a_std_max and b_std < b_std_max, std_sum


def is_color_correct(hsv, light_background=False):
    h = hsv[0][0]
    s = hsv[0][1]
    v = hsv[0][2]
    if not light_background:
        return (
                (s < 67 and v > 135) or
                ((h < 1 or h > 165) and s > 100 and v > 100) or
                (1 <= h < 21 and s > 80 and v > 100) or
                (21 <= h < 40 and s > 65 and v > 100) or
                (40 <= h < 85 and s > 80 and v > 60) or
                (90 <= h < 130 and s > 100 and v > 60)
        )
    else:
        return (
                (s < 8 and v > 135) or
                ((h < 1 or h > 165) and s > 100 and v > 100) or
                (1 <= h < 21 and s > 80 and v > 100) or
                (21 <= h < 40 and s > 65 and v > 100) or
                (40 <= h < 85 and s > 80 and v > 60) or
                (90 <= h < 130 and s > 100 and v > 60)
        )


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


# FUNKCJA do obliczania współrzędnej punktu pośrodku dwóch punktów
# WEJŚCIA:
#   -> Współrzędne punktów brzegowych
# WYJŚCIA:
#   -> Współrzędna punktu leżącego na środku punktów wejściowych
def half_point(p1, p2):
    half_x = int((p1[0] + p2[0])/2)
    half_y = int((p1[1] + p2[1])/2)
    return [half_x, half_y]


# FUNKCJA służąca do wyznaczenia listy współrzędnych wszystkich punktów interpolacji liniowej między punktami brzegowymi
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


def ang_three_points(p1, p2, p3, ccw=True, return_v_lens=False):
    p1 = np.array(p1)
    p2 = np.array(p2)
    p3 = np.array(p3)

    v21 = p1 - p2
    v23 = p3 - p2
    v21_len = np.linalg.norm(v21)
    v23_len = np.linalg.norm(v23)

    if v21_len == 0 or v23_len == 0:
        if return_v_lens:
            return 0.0, v21_len
        else:
            return 0.0

    cross_prod = v21[0] * v23[1] - v21[1] * v23[0]  # zależnie od znaku obrót clkwise lub counterclkwise

    ang_rad = np.arctan2(cross_prod, v21@v23)
    ang_deg = np.degrees(ang_rad)   # zakres (-180, 180] stopni

    # ccw = True: kolejne wierzchołki idą przeciwnie do wskazówek zegara
    # ccw = False: kolejne wierzchołki idą zgodnie ze wskazówkami zegara
    if ccw:
        ang_deg = -ang_deg

    ang = ang_deg % 360     # zakres [0, 360 stopni)

    if return_v_lens:
        return ang, v21_len
    else:
        return ang


def reduce_contour_size(all_nodes, perimeter, dist_eps, ang_eps, print_logs=False):
    contour_reduced = np.array(all_nodes[:].ravel())
    contour_reduced = np.resize(contour_reduced, (len(contour_reduced) // 2, 2))
    if print_logs:
        print("\n\n---- Redukcja konturu ----")
        print("\nKontur startowy (redukcja): \n", contour_reduced)
        print("\nObwód konturu: ", perimeter)
        print("")

    start_len = len(contour_reduced)
    red_finished = False
    i_rem_p = []

    min_dist = (dist_eps * (perimeter / len(contour_reduced)))
    if print_logs:
        print("Próg długości krawędzi: ", min_dist, "\n")

    for i in range(len(contour_reduced)):
        p_1 = contour_reduced[i % len(contour_reduced)]
        p_2 = contour_reduced[(i + 1) % len(contour_reduced)]

        dist = np.linalg.norm(p_2 - p_1)

        if dist < min_dist:
            i_rem = i % len(contour_reduced)
            i_rem_p.append((i_rem, dist))

        if print_logs:
            print(f"Długość krawędzi {i}: ", dist)

    if len(i_rem_p) != 0:
        i_rem_p = np.array(i_rem_p)
        if print_logs:
            print("\nIndeksy do usunięcia - krótkie krawędzie: \n", i_rem_p)

        sort_idx = np.argsort(i_rem_p[:, 1])
        i_rem_p = i_rem_p[sort_idx]
        len_diff = start_len - len(i_rem_p)
        if len_diff < 3:
            i_rem_p = i_rem_p[:len_diff, :]
        if len_diff <= 3:
            red_finished = True
        i_rem_p = i_rem_p.astype(int)
        contour_reduced = np.delete(contour_reduced, i_rem_p[:, 0], 0)
    else:
        if print_logs:
            print("\nIndeksy do usunięcia - krótkie krawędzie: \n", i_rem_p)

        if start_len <= 3:
            red_finished = True

    if print_logs:
        print("\nIndeksy do usunięcia (po redukcji) - krótkie krawędzie: \n", i_rem_p)
        print("\nKontur po redukcji (po usunięciu zbyt krótkich krawędzi): \n", contour_reduced)

    if not red_finished:
        i_rem_p = []
        if print_logs:
            print("")

        for i in range(len(contour_reduced)):
            p_1 = contour_reduced[i % len(contour_reduced)]
            p_2 = contour_reduced[(i + 1) % len(contour_reduced)]
            p_3 = contour_reduced[(i + 2) % len(contour_reduced)]

            ang = ang_three_points(p_1, p_2, p_3)
            ang_norm = abs(180 - ang)

            if ang_norm < ang_eps:
                i_rem = (i + 1) % len(contour_reduced)
                i_rem_p.append((i_rem, ang_norm))

            if print_logs:
                print(f"Kąt {i}: ", ang_norm)

        if len(i_rem_p) != 0:
            i_rem_p = np.array(i_rem_p)
            if print_logs:
                print("\nIndeksy do usunięcia - kąty: \n", i_rem_p)

            sort_idx = np.argsort(i_rem_p[:, 1])
            i_rem_p = i_rem_p[sort_idx]
            len_diff = start_len - len(i_rem_p)
            if len_diff < 3:
                i_rem_p = i_rem_p[:len_diff, :]
            i_rem_p = i_rem_p.astype(int)
            contour_reduced = np.delete(contour_reduced, i_rem_p[:, 0], 0)
        else:
            if print_logs:
                print("\nIndeksy do usunięcia - kąty: \n", i_rem_p)

        if print_logs:
            print("\nIndeksy do usunięcia (po redukcji) - kąty: \n", i_rem_p)

    return contour_reduced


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


def group_by_len(edges, min_dist=20, print_logs=False):
    if edges is None:
        return []

    if edges.shape == (0, 0) or edges.shape == (0, ):
        return []

    edges_sorted_idx = np.argsort(edges)
    edges_grouped = [edges[i] for i in edges_sorted_idx]

    groups = []
    last_edge = 0
    groups_nr = -1
    for i in range(len(edges)):
        edge = edges_grouped[i]
        if edge - last_edge >= min_dist or groups_nr == -1:
            groups.append([])
            groups_nr += 1
        groups[groups_nr].append(edge)
        last_edge = edge

    groups_mean = []
    for group in groups:
        group_mean = sum(group) / len(group)
        groups_mean.append((group_mean, len(group)))

    if print_logs:
        print("\nGrupy: ", groups)
        print("Średnia: ", groups_mean)

    return groups_mean


def find_lost_contours(all_contours, square_contours_with_area, mids_found_num, img_hsv, img_rgb, img_lab,
                       edge_approx=30, ang_eps=10, edge_len_eps=0.25, min_area_coef=1.2,
                       max_area=12500, nonsq_red_dist_eps=0.45, nonsq_red_ang_eps=0.3, nonsq_group_min_dist=20,
                       nonsq_inn_cont_k=0.65, nonsq_l_std_max=39, nonsq_ab_std_max=21, light_bg=True, print_logs=False):

    square_contours = [x for x, y in square_contours_with_area]
    areas = [y for x, y in square_contours_with_area]
    if len(square_contours) == 0:
        areas_mean = edge_approx ** 2
    else:
        areas_mean = sum(areas) / len(areas)

    # img = np.zeros((428, 480, 3))
    # img_2 = np.zeros((428, 480, 3))

    if print_logs:
        print("\nŚrednie pole: ", areas_mean)

    correct_contours = []
    edges_list = []
    angles_list = []
    areas_list = []
    for cont in all_contours:
        if any(cont is sq for sq in square_contours):
            continue
        else:
            area = cv2.contourArea(cont)
            if area < min_area_coef * areas_mean:
                if print_logs:
                    print("\nOdrzucono kontur - zbyt małe pole powierzchni: ", area)
                    continue
            elif area > max_area or area > (9 - mids_found_num) * areas_mean:
                if print_logs:
                    print("\nOdrzucono kontur - zbyt duże pole powierzchni: ", area)
                    continue
            else:
                # draw_contour(img, cont, color=(127, 127, 127))
                # cv2.imshow("Kontur przed redukcją", img)
                # cv2.waitKey(500)

                perimeter = cv2.arcLength(cont, False)
                cont = reduce_contour_size(cont, perimeter, dist_eps=nonsq_red_dist_eps, ang_eps=nonsq_red_ang_eps,
                                           print_logs=print_logs)

                cont = np.array(cont)
                if print_logs:
                    print("Kontur uproszczony: ", cont)

                # if print_logs:
                #     draw_contour(img_2, cont, color=(255, 255, 255))
                #     cv2.imshow("Kontury po redukcji", img_2)
                #     cv2.waitKey(1)

                areas = []
                edges = []
                angles = []
                for i in range(len(cont)):
                    p0 = cont[i % len(cont)]
                    p1 = cont[(i + 1) % len(cont)]
                    p2 = cont[(i + 2) % len(cont)]

                    ang, len_v1 = ang_three_points(p0, p1, p2, return_v_lens=True)

                    v1 = np.array(p0 - p1)
                    v2 = np.array(p2 - p1)

                    len_v1 = np.linalg.norm(v1)
                    len_v2 = np.linalg.norm(v2)

                    edges.append(len_v1)
                    angles.append(ang)
                    areas.append(area)

                edges = np.array(edges)
                angles = np.array(angles)
                areas = np.array(areas)
                angles_diff = np.minimum.reduce([np.abs(90 - angles), np.abs(180 - angles), np.abs(270 - angles)])
                angles_diff_std = np.mean(angles_diff)

                if print_logs:
                    print("\nDługości krawędzi: ", edges)
                    print("Kąty: ", angles)
                    print('Pole powierzchni: ', area)
                    print("Odchylenie kątów (od 90 lub 180 stopni): ", angles_diff_std, "\n")

                if angles_diff_std > ang_eps:
                    continue

                edges_grouped = group_by_len(edges, min_dist=nonsq_group_min_dist, print_logs=print_logs)
                correct_edge_len = True
                for edge_len, nr_edges in edges_grouped:
                    diff = abs((edge_len / edge_approx) - max(np.round(edge_len / edge_approx), 1))          # odchył od wielokrotności długości krawędzi kafelka
                    if print_logs:
                        print("Średni odchył: ", diff)
                    if diff >= edge_len_eps:
                        correct_edge_len = False

                if not correct_edge_len:
                    if print_logs:
                        print("Niepoprawne długości krawędzi")
                    continue

                cont = np.array(cont[:].ravel())
                cont = np.resize(cont, (len(cont) // 2, 2))

                inn_cont = inner_contour(cont, k=nonsq_inn_cont_k)
                hsv_mean, _ = colors_mean_std_in_circuit(img_hsv, inn_cont)
                _, lab_std = colors_mean_std_in_circuit(img_lab, inn_cont)

                if not is_color_correct([hsv_mean], light_background=light_bg):
                    if print_logs:
                        print("\nNiepoprawny kolor: ", hsv_mean)
                    continue

                if print_logs:
                    h_mean, s_mean, v_mean = hsv_mean
                    print(f"\nŚrednia pikseli dla HSV:   {h_mean:.3f},  {s_mean:.3f},  {v_mean:.3f}")
                    l_std, a_std, b_std = lab_std
                    print(f"Odch. standardowe pikseli dla LAB:   {l_std:.3f},  {a_std:.3f},  {b_std:.3f}")

                if check_color_uniformity_lab(lab_std, l_std_max=nonsq_l_std_max, a_std_max=nonsq_ab_std_max,
                                              b_std_max=nonsq_ab_std_max)[0]:
                    if print_logs:
                        print("Kolor konturu jednolity")
                else:
                    if print_logs:
                        print("Kolor konturu niejednolity")
                    continue

                if print_logs:
                    print("Zaakceptowano kontur")

                correct_contours.append(cont)
                edges_list.append(edges)
                angles_list.append(angles)
                areas_list.append(areas)

    # for cont in correct_contours:
    #     draw_contour(img, cont, color=(255, 255, 255))
    #     cv2.imshow("Kontur", img)
    #     cv2.waitKey(2000)

    return correct_contours, edges_list, angles_list


def is_square_and_color_correct(contour, img_hsv, img_rgb,
                                dim_eps=0.1, area_eps=0.1, min_area = 0.002,
                                sq_inn_cont_k=0.65, sq_rgb_std_max=25, light_bg=True,
                                print_logs=False):
    rect_surrounding = cv2.minAreaRect(contour)
    (x_c, y_c), (w, h), ang = rect_surrounding
    if print_logs:
        print("\n\nŚrodek prostokąta: ", (int(x_c), int(y_c)))
        print("Wymiary prostokąta (szerokość x wysokość): ", (int(w), int(h)))
        print("Kąt obrotu prostokąta (stopnie): ", int(ang))

    if abs(w - h) >= (dim_eps * min(w, h)):
        if print_logs:
            print("\nNiepoprawne wymiary: szerokość != wysokość")
        return False, 0

    contour_surf_area = cv2.contourArea(contour)
    rect_surrounding_surf_area = w * h

    if print_logs:
        print("\nPole wewnątrz konturu: ", int(contour_surf_area))
        print("Pole prostokąta ograniczającego kontur: ", int(rect_surrounding_surf_area))

    if contour_surf_area < min_area * (img_hsv.shape[0] * img_hsv.shape[1]):
        if print_logs:
            print("\nPole wewnątrz konturu zbyt małe")
        return False, 0

    if (abs(contour_surf_area - rect_surrounding_surf_area) >=
            area_eps * min(contour_surf_area, rect_surrounding_surf_area)):
        if print_logs:
            print("\nPole wewnątrz konturu != pole prostokąta ograniczająego")
        return False, 0

    contour = np.array(contour[:].ravel())
    contour = np.resize(contour, (len(contour) // 2, 2))

    inn_cont = inner_contour(contour, k=sq_inn_cont_k)
    hsv_mean, _ = colors_mean_std_in_circuit(img_hsv, inn_cont)
    _, rgb_std = colors_mean_std_in_circuit(img_rgb, inn_cont)

    if not is_color_correct([hsv_mean], light_background=light_bg):
        if print_logs:
            print("\nNiepoprawny kolor: ", hsv_mean)
        return False, 0

    if print_logs:
        h_mean, s_mean, v_mean = hsv_mean
        print(f"\nŚrednia pikseli dla HSV:   {h_mean:.3f},  {s_mean:.3f},  {v_mean:.3f}")
        r_std, g_std, b_std = rgb_std
        print(f"Odch. standardowe pikseli dla RGB:   {r_std:.3f},  {g_std:.3f},  {b_std:.3f}")

    # if check_color_uniformity(rgb_std, r_std_max=sq_rgb_std_max, g_std_max=sq_rgb_std_max, b_std_max=sq_rgb_std_max)[0]:
    #     if print_logs:
    #         print("Kolor konturu jednolity\n")
    #         print("Kontur kafelka: ")
    #         print("\nKafelek znaleziony")
    # else:
    #     if print_logs:
    #         print("Kolor konturu niejednolity")
    #     return False, 0

    return True, contour_surf_area


def group_by_area(contours, contours_areas, min_dist):
    if len(contours) == 0:
        return []

    areas_sorted_idx = np.argsort(contours_areas)
    contours = [contours[i] for i in areas_sorted_idx]
    contours_areas = [contours_areas[i] for i in areas_sorted_idx]

    groups = []
    last_area = 0
    groups_nr = -1
    for i in range(len(contours)):
        area = contours_areas[i]
        if area - last_area >= min_dist or groups_nr == -1:
            groups.append([])
            groups_nr += 1
        groups[groups_nr].append((contours[i], contours_areas[i]))
        last_area = area

    if len(groups) > 1:
        groups.sort(key=lambda x: len(x))
    biggest_group = groups[-1]

    return biggest_group


def remove_duplicate_contours(contours, max_dist=15, print_logs=False):
    dist_mat = np.zeros((len(contours), len(contours)))
    centers = []

    if print_logs:
        print("\nŚrodki ciężkości konturów (przed usunięciem duplikatów): ")

    for i in range(len(contours)):
        cont, _ = contours[i]
        m = cv2.moments(cont)
        x_c = m['m10'] / m['m00']
        y_c = m['m01'] / m['m00']
        centers.append(np.array([x_c, y_c]))
        if print_logs:
            print(f"[{int(x_c)}, {int(y_c)}]")
        for j in range(i):
            if i == j:
                dist_mat[i, j] = 0
            else:
                x_c2, y_c2 = centers[j]
                s1 = np.array([x_c, y_c])
                s2 = np.array([x_c2, y_c2])
                dist_ij = np.linalg.norm(s2 - s1)
                dist_mat[i, j] = dist_ij
                dist_mat[j, i] = dist_ij

    if print_logs:
        print("\nMacierz dystansów (przed usunięciem duplikatów): \n", dist_mat.astype(int))

    mids_too_close = (dist_mat < max_dist).astype(int)
    np.fill_diagonal(mids_too_close, 0)
    mids_too_close_idx = np.argwhere(mids_too_close == 1)
    mids_too_close_idx = np.sort(mids_too_close_idx, axis=1)
    mids_too_close_idx = np.unique(mids_too_close_idx, axis=0)
    if print_logs:
        print("\nMacierz indeksów do usunięcia: \n", mids_too_close_idx)

    idx_to_remove = mids_too_close_idx[:, 1]
    idx_to_remove = np.unique(idx_to_remove)

    if print_logs:
        print("\nIndeksy konturów do usunięcia (duplikaty): ", idx_to_remove)

    dist_mat_updated = np.delete(dist_mat, idx_to_remove, axis=0)
    dist_mat_updated = np.delete(dist_mat_updated, idx_to_remove, axis=1)

    i = 0
    for idx in idx_to_remove:
        centers.pop(idx - i)
        contours.pop(idx - i)
        i += 1

    if print_logs:
        print("\nŚrodki ciężkości kafelków (po usunięciu duplikatów): ")
        for xc, yc in centers:
            print(f"({xc}, {yc})")
        print("\nMacierz dystansów (po usunięciu duplikatów): \n", dist_mat_updated.astype(int))

    return contours, centers, dist_mat_updated


def draw_mids(mids, img):
    for mid in mids:
        for m in range(5):
            for n in range(5):
                img[mid[1] - 2 + m, mid[0] + n] = [127, 127, 127]


def decide_next_dir(prev_dir, edge, angle, edge_len):
    if prev_dir[0] > 0 and prev_dir[1] == 0:
        prev_dir_num = 0
    elif prev_dir[0] == 0 and prev_dir[1] < 0:
        prev_dir_num = 1
    elif prev_dir[0] < 0 and prev_dir[1] == 0:
        prev_dir_num = 2
    elif prev_dir[0] == 0 and prev_dir[1] > 0:
        prev_dir_num = 3
    else:
        raise Exception("Niepoprawny kierunek")

    dir_list = [np.array((1, 0)), np.array((0, -1)), np.array((-1, 0)), np.array((0, 1))]
    move_len = max(int(np.round(edge / (edge_len * 1.1))), 1)  # poprawka - niedoszacowanie długości krawędzi
    move_angle = int(np.round(angle / 90))

    # Kierunki:
    # (1, 0); (-1, 0), (0, -1), (1, 0), (0, 1)
    # (0, -1); (0, 1), (-1, 0), (0, -1), (1, 0)
    # (-1, 0); (1, 0), (0, 1), (-1, 0), (0, -1)
    # (0, 1); (0, -1), (1, 0), (0, 1), (-1, 0)

    next_dir = move_len * dir_list[(prev_dir_num + 2 - move_angle) % len(dir_list)]
    return next_dir


def find_mids_in_grid_contour(grid_contour):
    offset_to_0 = np.min(grid_contour, axis=0)
    contour_offset = grid_contour - offset_to_0
    max_point = np.max(contour_offset, axis=0)

    grid = np.zeros((max_point[1], max_point[0])).astype(np.uint8)
    cv2.drawContours(grid, [contour_offset], -1, color=255, thickness=cv2.FILLED)
    y_idx, x_idx = np.where(grid == 255)
    grid_mids = np.column_stack((x_idx + 0.5 + offset_to_0[0], y_idx + 0.5 + offset_to_0[1]))

    mask_inside = np.array([cv2.pointPolygonTest(grid_contour, (float(mid[0]), float(mid[1])),
                                                 measureDist=False) >= 0 for mid in grid_mids])
    grid_mids = grid_mids[mask_inside]

    return grid_mids


def find_mids_coords_based_on_grid_coords(point_0, grid_coords, tile_edge, print_logs=False):
    if print_logs:
        print("\nPunkt bazowy: ", point_0)

    found_mids = []
    for mid_grid in grid_coords:
        mid_grid_updated = np.array((mid_grid[0], -mid_grid[1]))
        mid = (point_0 + mid_grid_updated * tile_edge).astype(int)
        found_mids.append(mid)

    return found_mids


def mids_from_group_of_square_contours(square_contours, contour_edges, contour_angles, edge_len, print_logs=False):
    mids = []
    if print_logs:
        print("\n\n ----------- POSZUKIWANIE ŚRODKÓW (KONTURÓW NIEKWADRATOWYCH) ----------")
        print("\nSzacowana długość krawędzi: ", edge_len)

    contour_fragments = []
    for i in range(len(square_contours)):
        nodes = square_contours[i]
        edges = contour_edges[i]
        angles = contour_angles[i]
        contour_fragment = {j: (nodes[j], edges[j], angles[j - 1]) for j in range(len(nodes))}
        contour_fragments.append(contour_fragment)

    if print_logs:
        print("\nKontury: węzły, długości, kąty: ", contour_fragments)

    first_dirs = [(contour_fragments[j][1][0] - contour_fragments[j][0][0]) for j in range(len(contour_fragments))]
    if print_logs:
        print("Kierunki początkowe: ", first_dirs)

    for i in range(len(first_dirs)):
        first_dir = first_dirs[i]
        if abs(first_dir[0]) >= abs(first_dir[1]) and first_dir[0] > 0:
            new_first_dir = np.array((1, 0))
        elif abs(first_dir[0]) >= abs(first_dir[1]) and first_dir[0] < 0:
            new_first_dir = np.array((-1, 0))
        elif abs(first_dir[0]) < abs(first_dir[1]) and first_dir[1] > 0:
            new_first_dir = np.array((0, -1))
        elif abs(first_dir[0]) < abs(first_dir[1]) and first_dir[1] < 0:
            new_first_dir = np.array((0, 1))
        else:
            raise Exception("Niepoprawny pierwszy kierunek")
        first_dirs[i] = new_first_dir * max(int(np.round(contour_fragments[i][0][1] / edge_len)), 1)

    if print_logs:
        print("Kierunki początkowe (siatka 3x3): ", first_dirs)
        print("")

    dirs_grid_33 = []
    contours_grid_33 = []
    for i in range(len(contour_fragments)):
        dir = first_dirs[i]
        act_point = dir
        contour_grid_33 = [act_point.copy()]
        moves_list = [act_point.copy()]
        for j in range(len(contour_fragments[i]) - 1):
            next_dir = decide_next_dir(dir, contour_fragments[i][j+1][1], contour_fragments[i][j+1][2], edge_len)
            moves_list.append(next_dir)
            act_point += next_dir
            contour_grid_33.append(act_point.copy())
            dir = next_dir
        dirs_grid_33.append(moves_list)
        contours_grid_33.append(contour_grid_33)
        contour_grid_33 = np.array(contour_grid_33)
        contour_squares_num = int(cv2.contourArea(contour_grid_33))
        contour_grid_peri = np.sum(np.abs(moves_list))

        edge_approx = np.sum(contour_edges[i]) // contour_grid_peri
        grid_mids = find_mids_in_grid_contour(contour_grid_33)
        mids_found = find_mids_coords_based_on_grid_coords(contour_fragments[i][0][0], grid_mids, edge_approx,
                                                           print_logs=print_logs)
        if contour_squares_num > 1:
            mids.extend(mids_found)

        if print_logs:
            print(f"\nKierunki dla konturu nr {i} (siatka 3x3): {moves_list}")
            print(f"Kontur nr {i} (siatka 3x3):\n {contour_grid_33}")
            print(f"Kontur nr {i} - liczba kafelków: {contour_squares_num}")
            print(f"Środki kafelków (siatka 3x3) - kontur nr {i}: \n{grid_mids}")
            print(f"Długość kafelka (na podstawie konturu nr {i}): ", edge_approx)
            print(f"Znalezione środki dla konturu nr {i} (siatka 3x3): \n", mids_found)

    if print_logs:
        print("\nZnalezione środki (konturów niekwadratowych):")
        print(mids)

    return mids


def recover_lost_squares_fs(mid_points, contours, img, im_HSV, img_rgb, edge_length, find_area_k=1.75, print_logs=False, improve_fact=1.2, img_boundary_offset=20, max_iter=250, max_std=1.3,
                            rec_max_incl_coef=0.15, rec_rgb_std=14, rec_diff_6_coef=0.15, rec_char_min_dist_coef=1, rec_char_6_min_dist_coef=0.8, rec_6_both_opt_max_std=300, rec_6_max_iter=10,
                            rec_borders=[0, 1.23, 1.82, 2.22, 2.55], bord_2_3_4=[14, 37.5], bord_2_3_4_max_ang=2, bord_1_2_tol=0.39, bord_0_1_tol=0.39, light_bg=False):

    if mid_points is None or ((isinstance(mid_points, List) or isinstance(mid_points, np.ndarray))
                              and len(mid_points) == 0):
        raise Exception("Nie znaleziono wcześniej żadnego środka - rekonstrukcja niemożliwa")

    # print("mid: ", mid_points)
    # for mid in mid_points:
    #     for m in range(5):
    #         for n in range(5):
    #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
    # cv2.imshow("img", img)
    # cv2.waitKey(0)

    start_len = len(mid_points)

    mid_array = np.array(mid_points)
    mid_points_idx = sort_by_y(mid_array)
    mid_array = np.array(mid_array[mid_points_idx])
    mid_points_idx = sort_by_x(mid_array)

    mid_points = mid_array[mid_points_idx]
    if print_logs:
        print("\n\n --------- REKONSTRUKCJA ŚCIANKI KOSTKI ----------")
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
            dist_sorted = np.sort(dist_arr_inf, axis=None)
            dist_sorted = dist_sorted[::2]
            mid_points = np.delete(mid_points, idx_to_remove, axis=0)
            if len(mid_points) >= 6:
                min_dist = np.mean(dist_sorted[:min_num])
            else:
                min_dist = edge_length
                min_dist *= improve_fact

            if print_logs:
                print("Po poprawce (redukcja konturów zbyt odległych): \n", dist_arr, "\n")
                print("Środki kafelków: \n", mid_points, "\n")
        else:
            break
    if print_logs:
        print(f"Szacunkowa długość krawędzi kafelka: {min_dist:2f} \n")

    borders = rec_borders.copy()
    borders.extend([img.shape[0], np.inf])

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
        contour_edge_dirs = []
        contour_edge_inclinations = []
        for cont in contours:
            cont = cont[np.argsort(cont[:, 0])]
            cont1 = cont[:2, :]
            cont1 = cont1[np.argsort(cont1[:, 1])]
            cont2 = cont[2:, :]
            cont2 = cont2[np.argsort(cont2[:, 1], descending=True)]
            cont = np.vstack((cont1, cont2))
            edge_1 = cont[1, :] - cont[0, :]
            edge_2 = cont[2, :] - cont[3, :]
            contour_edge_dirs.append(edge_1)
            contour_edge_dirs.append(edge_2)

            inclination_1 = np.min(edge_1)/np.max(edge_1)
            inclination_2 = np.min(edge_2)/np.max(edge_2)
            contour_edge_inclinations.append(inclination_1)
            contour_edge_inclinations.append(inclination_2)

        incl_med = np.median(contour_edge_inclinations)
        incl_std = np.std(contour_edge_inclinations)

        contour_edge_dirs_act_idx = np.argwhere(contour_edge_inclinations < (incl_med + incl_std * max_std)).flatten()
        contour_edge_dirs_act = np.array(contour_edge_dirs)[contour_edge_dirs_act_idx]
        dir_vect = (np.mean(contour_edge_dirs_act, axis=0)).astype(int)

    else:
        dir_vect = mid_points[zero_dist[0][0]] - mid_points[zero_dist[0][1]]

    if abs(min(dir_vect)) > abs(rec_max_incl_coef * max(dir_vect)) and (abs(dir_vect[0]) + abs(dir_vect[1])) < 40:
        dir_vect = np.array([max(dir_vect), min(dir_vect)/abs(min(dir_vect))])

    if print_logs:
        print("\nKierunek kafelków: ", dir_vect, "\n")

    dist_arr_classified = borders_2_3_4(dist_arr_classified, dist_arr, min_dist, borders[3], borders[4], dir_vect,
                                      mid_points, max_ang=bord_2_3_4_max_ang, ang_bord=bord_2_3_4)

    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect, mid_points,
                                      tol=bord_1_2_tol)

    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect, mid_points,
                                      tol=bord_0_1_tol)

    if print_logs:
        print("Macierz klas odległości między środkami kafelków - zaktualizowana: \n", dist_arr_classified)

    find_radius = min_dist / find_area_k
    if print_logs:
        print("\nMinimalna odległość nowego środka od pozostałych: ", find_radius)

    min_ij = 0

    # for mid in mid_points:
    #     for m in range(5):
    #         for n in range(5):
    #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
    # cv2.imshow("img", img)
    # cv2.waitKey(0)

    iter = 0
    while len(mid_points) < 9:
        if iter >= max_iter:
            raise Exception("Rekonstrukcja ścianki kostki nieudana - przekroczono maksymalną liczbę prób")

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
                        elif (p1[0] >= img.shape[1] - img_boundary_offset or p1[1] >= img.shape[0] - img_boundary_offset
                              or p1[0] < img_boundary_offset or p1[1] < img_boundary_offset):
                            new_p1 = False
                            if print_logs:
                                print("Punkt poza obrazem")

                        if np.sqrt((mid[0] - p2[0]) ** 2 + (mid[1] - p2[1]) ** 2) < find_radius:
                            new_p2 = False
                        elif (p2[0] >= img.shape[1] - img_boundary_offset or p2[1] >= img.shape[0] - img_boundary_offset
                              or p2[0] < img_boundary_offset or p2[1] < img_boundary_offset):
                            new_p2 = False
                            if print_logs:
                                print("Punkt poza obrazem")
                    if new_p1 :
                        new_points.append(p1)
                    if new_p2:
                        new_points.append(p2)

                elif len(mid_points) <= 6 and dist_arr_classified[i, j] == 2 and ((i >= min_ij) or (j >= min_ij)):
                    s = ((mid_points[i] + mid_points[j]) / 2).astype(int)
                    new_s = True
                    for mid in mid_points:
                        if np.sqrt((mid[0] - s[0]) ** 2 + (mid[1] - s[1]) ** 2) < find_radius:
                            new_s = False
                        elif (s[0] >= img.shape[1] - img_boundary_offset or s[1] >= img.shape[0] - img_boundary_offset or
                              s[0] < img_boundary_offset or s[1] < img_boundary_offset):
                            new_s = False
                            if print_logs:
                                print("Punkt poza obrazem")
                    if new_s:
                        new_points.append(s)

        if len(new_points) == 0:
            if len(mid_points) < 4:
                if print_logs:
                    print("\nZnaleziono mniej niż 4 punkty")
                    print("...")

                check_nr = 0
                new_point_found = False
                iter_eq4 = 0
                while len(mid_points) < 4:
                    if iter_eq4 >= max_iter:
                        raise Exception("Rekonstrukcja ścianki kostki nieudana - przekroczono maksymalną liczbę prób")

                    while not new_point_found:
                        new_point_found = False
                        if (check_nr % 2) == 0 and check_nr < 6:
                            diff = (improve_fact * dir_vect).astype('int')
                        elif (check_nr % 2) == 1 and check_nr < 6:
                            diff = (improve_fact * np.array([-dir_vect[1], dir_vect[0]])).astype('int')
                            diff = (min_dist/np.linalg.norm(diff)) * diff
                        else:
                            raise Exception("Poszukiwanie kafelków nieudane - sprawdzono wszystkie możliwości")
                        new_p1 = mid_points[check_nr // 2] - diff
                        new_p2 = mid_points[check_nr // 2] + diff

                        if start_len > 1:
                            char_points0 = char_square_points_from_center(new_p1, rec_char_min_dist_coef * min_dist)
                        else:
                            char_points0 = char_square_points_from_center(new_p1, 0.5 * rec_char_min_dist_coef * min_dist)

                        if start_len > 1:
                            char_points1 = char_square_points_from_center(new_p2, rec_char_min_dist_coef * min_dist)
                        else:
                            char_points1 = char_square_points_from_center(new_p2, 0.5 * rec_char_min_dist_coef * min_dist)

                        char_points = [char_points0, char_points1]
                        tests_passed = [0, 0]
                        rgb_std_sum = [0, 0]

                        for iter in range(len(char_points)):
                            ch = char_points[iter]
                            if not (ch[1][0] >= img.shape[1] or ch[1][1] >= img.shape[0] or ch[1][0] < 0 or
                                    ch[1][1] < 0):
                                hsv_mean, _ = colors_mean_std_in_circuit(im_HSV, ch)
                                _, rgb_std = colors_mean_std_in_circuit_rgb(img_rgb, ch)

                                if print_logs:
                                    print(f"\nKandydat na nowy kafelek nr {iter + 1}: średnia pikseli dla HSV: "
                                          f"{hsv_mean}")
                                    print(f"Kandydat na krawędź nr {iter + 1}: odch. standardowe pikseli dla RGB: "
                                          f"{rgb_std}")
                                if is_color_correct([hsv_mean], light_background=light_bg):
                                    tests_passed[iter] += 1
                                col_uni, std_sum = check_color_uniformity(rgb_std, r_std_max=rec_rgb_std, g_std_max=rec_rgb_std, b_std_max=rec_rgb_std)
                                if col_uni:
                                    tests_passed[iter] += 1
                                rgb_std_sum[iter] = std_sum
                            else:
                                if print_logs:
                                    print("Punkt poza obrazem")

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
                    if print_logs:
                        print("\nAktualne środki: ", mid_points)

                    # for m in range(5):
                    #     for n in range(5):
                    #         img[mid[1] + m, mid[0] + n] = [127, 127, 127]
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
                        dist_arr_classified = np.where((borders[i] * min_dist < dist_arr_inf), i, dist_arr_classified)

                    dist_arr_classified = borders_2_3_4(dist_arr_classified, dist_arr, min_dist, borders[3],
                                                        borders[4], dir_vect, mid_points, max_ang=bord_2_3_4_max_ang,
                                                        ang_bord=bord_2_3_4)

                    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                                        mid_points, tol=bord_1_2_tol)

                    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect,
                                                        mid_points, tol=bord_0_1_tol)
                    new_point_found = False
                    if print_logs:
                        print("\nMacierz klas odległości między środkami kafelków: ")
                        print(dist_arr_classified)

                    iter_eq4 += 1

            iter_gt4 = 0
            if len(mid_points) == 4:
                # print("2")
                # Możliwe układy kafelków (x - kafelek zidentyfikowany, o - kafelek niezidentyfikowany):
                #
                # o x x     x x o     o o o     o o o
                # o x x LUB x x o LUB x x o LUB o x x
                # o o o     o o o     x x o     o x x

                if iter_gt4 >= max_iter:
                    raise Exception("Rekonstrukcja ścianki kostki nieudana - przekroczono maksymalną liczbę prób")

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
                        if not (points[0][0] >= img.shape[1] - img_boundary_offset or points[1][0] >= img.shape[1] -
                                img_boundary_offset or points[0][1] >= img.shape[0] - img_boundary_offset or
                                points[1][1] >= img.shape[0] - img_boundary_offset or points[0][0] < img_boundary_offset
                                or points[1][0] < img_boundary_offset or points[0][1] < img_boundary_offset or
                                points[1][1] < img_boundary_offset):
                            if start_len > 1:
                                char_points0 = char_square_points_from_center(points[0], rec_char_min_dist_coef * min_dist)
                            else:
                                char_points0 = char_square_points_from_center(points[0], 0.5 * rec_char_min_dist_coef * min_dist)

                            if start_len > 1:
                                char_points1 = char_square_points_from_center(points[1], rec_char_min_dist_coef * min_dist)
                            else:
                                char_points1 = char_square_points_from_center(points[1], 0.5 * rec_char_min_dist_coef * min_dist)

                            hsv_mean_1, _ = colors_mean_std_in_circuit(im_HSV, char_points0)
                            _, rgb_std_1 = colors_mean_std_in_circuit_rgb(img_rgb, char_points0)
                            if print_logs:
                                print(f"\nKandydat na krawędź nr {iter+1}: średnia pikseli dla HSV: {hsv_mean_1}")
                                print(f"Kandydat na krawędź nr {iter+1}: odch. standardowe pikseli dla RGB: {rgb_std_1}")
                            if is_color_correct([hsv_mean_1], light_background=light_bg):
                                tests_passed[iter] += 1
                            col_uni, std_sum = check_color_uniformity(rgb_std_1, r_std_max=rec_rgb_std, g_std_max=rec_rgb_std, b_std_max=rec_rgb_std)
                            if col_uni:
                                tests_passed[iter] += 1
                            rgb_std_sum[iter] += std_sum

                            hsv_mean_2, _ = colors_mean_std_in_circuit(im_HSV, char_points1)
                            _, rgb_std_2 = colors_mean_std_in_circuit_rgb(img_rgb, char_points1)
                            if print_logs:
                                print(f"\nKandydat na krawędź nr {iter+1}: średnia pikseli dla HSV: {hsv_mean_2}")
                                print(f"Kandydat na krawędź nr {iter+1}: odch. standardowe pikseli dla RGB: {rgb_std_2}")
                            if is_color_correct([hsv_mean_2], light_background=light_bg):
                                tests_passed[iter] += 1
                            col_uni, std_sum = check_color_uniformity(rgb_std_2, r_std_max=rec_rgb_std, g_std_max=rec_rgb_std, b_std_max=rec_rgb_std)
                            if col_uni:
                                tests_passed[iter] += 1
                            rgb_std_sum[iter] += std_sum
                        else:
                            if print_logs:
                                print("Punkt poza obrazem")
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
                    if print_logs:
                        print("\nAktualne środki: ", mid_points)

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
                        dist_arr_classified = np.where((borders[i] * min_dist < dist_arr_inf), i, dist_arr_classified)

                    dist_arr_classified = borders_2_3_4(dist_arr_classified, dist_arr, min_dist, borders[3],
                                                        borders[4], dir_vect, mid_points, max_ang=bord_2_3_4_max_ang,
                                                        ang_bord=bord_2_3_4)

                    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                                        mid_points, tol=bord_1_2_tol)

                    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect,
                                                        mid_points, tol=bord_0_1_tol)
                    if print_logs:
                        print("\nMacierz klas odległości między środkami kafelków: ")
                        print(dist_arr_classified)
                iter_gt4 += 1


            iter_eq6 = 0
            if len(mid_points) == 6:

                # print("3")
                # Możliwe układy kafelków (x - kafelek zidentyfikowany, o - kafelek niezidentyfikowany):
                #
                # o x x     o o o     x x o     x x x
                # o x x LUB x x x LUB x x o LUB x x x
                # o x x     x x x     x x o     o o o)

                # print(mid_points)
                # for mid in mid_points:
                #     for m in range(5):
                #         for n in range(5):
                #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]
                # cv2.imshow("img", img)
                # cv2.waitKey(0)

                if iter_eq6 >= max_iter:
                    raise Exception("Rekonstrukcja ścianki kostki nieudana - przekroczono maksymalną liczbę prób")

                if 4 not in dist_arr_classified and (np.sum((dist_arr_classified == 2).astype('int')) == 4) and (np.sum((dist_arr_classified == 3).astype('int')) == 4):
                    reconstruction_not_clear = True
                    rec_iter = 0
                    while reconstruction_not_clear:
                        if rec_iter >= max_iter:
                            raise Exception(
                                "Rekonstrukcja ścianki kostki nieudana - przekroczono maksymalną liczbę prób ")

                        if print_logs:
                            print("\nZnaleziono 6 punktów")
                            print("...")
                            print("\nAktualne środki: ", mid_points)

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
                                diff_act = (layer[1] - layer[0]) + (((layer[1] - layer[0]) * rec_diff_6_coef * rec_iter).astype('int'))
                            else:
                                diff_act = (layer[1] - layer[0]) - (((layer[1] - layer[0]) * rec_diff_6_coef * rec_iter).astype('int'))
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
                            if not (points[0] >= img.shape[1] - img_boundary_offset or points[1] >= img.shape[0] -
                                    img_boundary_offset or points[0] < img_boundary_offset or
                                    points[1] < img_boundary_offset):
                                if start_len > 1:
                                    char_points = char_square_points_from_center(points, rec_char_6_min_dist_coef * min_dist)
                                else:
                                    char_points = char_square_points_from_center(points, 0.5 * rec_char_6_min_dist_coef * min_dist)

                                # --------- Kod pomocniczy do wyrysowania konturu wewnętrznego do ----------
                                # -------------- weryfikacji jego położenia na kafelku kostki --------------
                                # print("cont 1: ", np.array([[m.tolist() for m in char_points[1:]]]))
                                # draw_contour(img_rgb, np.array([[m.tolist() for m in char_points[1:]]]))

                                hsv_mean, _ = colors_mean_std_in_circuit(im_HSV, char_points[1:])
                                _, rgb_std = colors_mean_std_in_circuit_rgb(img_rgb, char_points[1:])
                                if print_logs:
                                    print("\nŚrednia pikseli dla HSV (dla kandydata 1): ", hsv_mean)
                                    print("Odch. standardowe pikseli dla RGB (dla kandydata 1): ", rgb_std)

                                if is_color_correct([hsv_mean], light_background=light_bg):
                                    tests_passed_p1 += 1
                                    all_colors_correct_1 += 1
                                col_uni, std_sum = check_color_uniformity(rgb_std, r_std_max=rec_rgb_std, g_std_max=rec_rgb_std, b_std_max=rec_rgb_std)
                                if col_uni:
                                    tests_passed_p1 += 1
                                rgb_std_sum_1 += std_sum
                            else:
                                if print_logs:
                                    print("Punkt poza obrazem")

                        tests_passed_p2 = 0
                        rgb_std_sum_2 = 0
                        all_colors_correct_2 = 0
                        for points in new_p2:
                            if not (points[0] >= img.shape[1] - img_boundary_offset or points[1] >= img.shape[0] -
                                    img_boundary_offset or points[0] < img_boundary_offset or
                                    points[1] < img_boundary_offset):
                                if start_len > 1:
                                    char_points = char_square_points_from_center(points, rec_char_6_min_dist_coef * min_dist)
                                else:
                                    char_points = char_square_points_from_center(points, 0.5 * rec_char_6_min_dist_coef * min_dist)

                                # --------- Kod pomocniczy do wyrysowania konturu wewnętrznego do ----------
                                # -------------- weryfikacji jego położenia na kafelku kostki --------------
                                # print("cont 2: ", np.array([[m.tolist() for m in char_points[1:]]]))
                                # draw_contour(img_rgb, np.array([[m.tolist() for m in char_points[1:]]]))

                                hsv_mean, _ = colors_mean_std_in_circuit(im_HSV, char_points[1:])
                                _, rgb_std = colors_mean_std_in_circuit_rgb(img_rgb, char_points[1:])
                                if print_logs:
                                    print("\nŚrednia pikseli dla HSV (dla kandydata 2):", hsv_mean)
                                    print("Odch. standardowe pikseli dla HSV (dla kandydata 2):", rgb_std)

                                if is_color_correct([hsv_mean], light_background=light_bg):
                                    tests_passed_p2 += 1
                                    all_colors_correct_2 += 1
                                col_uni, std_sum = check_color_uniformity(rgb_std, r_std_max=rec_rgb_std, g_std_max=rec_rgb_std, b_std_max=rec_rgb_std)
                                if col_uni:
                                    tests_passed_p2 += 1
                                rgb_std_sum_2 += std_sum
                            else:
                                if print_logs:
                                    print("Punkt poza obrazem")

                        if print_logs:
                            print(f"\nKandydat nr 1 - liczba testów pozytywnych: {tests_passed_p1}/6")
                            print(f"Kandydat nr 2 - liczba testów pozytywnych: {tests_passed_p2}/6")

                        if tests_passed_p1 > tests_passed_p2:
                            reconstruction_not_clear = False
                            if print_logs:
                                print("Krawędź 1. wybrano jako krawędź kostki")
                            mid_points = np.vstack((mid_points, new_p1))
                        elif tests_passed_p1 < tests_passed_p2:
                            reconstruction_not_clear = False
                            if print_logs:
                                print("Krawędź 2. wybrano jako krawędź kostki")
                            mid_points = np.vstack((mid_points, new_p2))
                        else:
                            if print_logs:
                                print("Sumaryczne odch. standardowe kanałów R, G i B kandydata nr 1: ", rgb_std_sum_1)
                                print("Sumaryczne odch. standardowe kanałów R, G i B kandydata nr 2: ", rgb_std_sum_2)
                            if rgb_std_sum_1 > rec_6_both_opt_max_std and rgb_std_sum_2 > rec_6_both_opt_max_std:
                                if rec_iter > rec_6_max_iter:
                                    raise Exception("Rekostrukcja niejednoznaczna")
                            else:
                                if rgb_std_sum_1 < rgb_std_sum_2:
                                    mid_points = np.vstack((mid_points, new_p1))
                                    if print_logs:
                                        print("Krawędź 1. wybrano jako krawędź kostki")
                                    reconstruction_not_clear = False
                                elif rgb_std_sum_1 > rgb_std_sum_2:
                                    mid_points = np.vstack((mid_points, new_p2))
                                    if print_logs:
                                        print("Krawędź 2. wybrano jako krawędź kostki")
                                    reconstruction_not_clear = False
                                elif rgb_std_sum_1 == rgb_std_sum_2 and rec_iter > rec_6_max_iter:
                                    raise Exception("Rekonstrukcja niejednoznaczna")
                        rec_iter += 1
                        if print_logs:
                            print("\nAktualne środki: ", mid_points)

                    return mid_points, dir_vect

                iter_eq6 += 1

        # if len(mid_points) == 4:
        #     print("mid: ", mid_points)
        #     for mid in mid_points:
        #         for m in range(5):
        #             for n in range(5):
        #                 img[mid[1] + m, mid[0] + n] = [127, 127, 127]
        #     cv2.imshow("img", img)
        #     cv2.waitKey(0)

        new_points = np.unique(np.array(new_points), axis=0)
        if new_points is None or ((isinstance(new_points, List)) or (isinstance(new_points, np.ndarray)) and len(new_points) == 0):
            iter += 1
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

        if print_logs:
            print("\nAktualne środki: ", mid_points)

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
                                            mid_points, max_ang=bord_2_3_4_max_ang, ang_bord=bord_2_3_4)
        dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                            mid_points, tol=bord_1_2_tol)
        dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect, mid_points,
                                            tol=bord_0_1_tol)
        if print_logs:
            print("\nMacierz klas odległości między środkami kafelków - zaktualizowana:")
            print(dist_arr_classified)

        iter += 1

    if len(mid_points) > 9:
        dist_arr = np.where(dist_arr == 0, np.inf, dist_arr)
        too_low_dists = np.where(dist_arr < edge_length, 1, 0)
        too_low_dists_sum = np.sum(too_low_dists, axis=0)
        too_low_dists_sum_sorted = np.argsort(too_low_dists_sum)[::-1]
        points_to_remove_num = len(mid_points) - 9
        points_to_remove_ind = too_low_dists_sum_sorted[:points_to_remove_num]
        if print_logs:
            print("Indeksy nadmiarowych punktów: ", points_to_remove_ind)
        mid_points = np.delete(mid_points, points_to_remove_ind, axis=0)

    return mid_points, dir_vect


def oriented_bounding_box_for_angle(mid_points, angle_deg):
    mid_points = np.asarray(mid_points, dtype=np.float32)

    inv_mat = cv2.getRotationMatrix2D((0, 0), angle_deg, 1.0)[:, :2]
    fwd_mat = cv2.getRotationMatrix2D((0, 0), -angle_deg, 1.0)[:, :2]

    mid_points_rotated = mid_points @ inv_mat.T

    min_x, min_y = mid_points_rotated.min(axis=0)
    max_x, max_y = mid_points_rotated.max(axis=0)

    obb = np.array([
        [min_x, min_y],
        [max_x, min_y],
        [max_x, max_y],
        [min_x, max_y]
    ], dtype=np.float32)

    obb = (obb @ fwd_mat.T).astype(int)
    return obb


def update_mid_points_locations_through_bounding_box(mid_points, ang, size=0.9):
    new_mid_points = []
    # min_rect = cv2.minAreaRect(mid_points)
    # bounding_box = cv2.boxPoints(min_rect).astype(int)
    bounding_box = oriented_bounding_box_for_angle(mid_points, np.rad2deg(ang))
    bounding_box = inner_contour(bounding_box, k=size)

    for i in range(4):
        point_1 = bounding_box[i % 4]
        point_2 = bounding_box[(i+1) % 4]
        point_3 = half_point(point_1, point_2)
        new_mid_points.append(point_1)
        new_mid_points.append(point_3)
    new_mid_points.append(half_point(bounding_box[0], bounding_box[2]))
    new_mid_points = np.array(new_mid_points)
    return new_mid_points


# FUNKCJA do skutecznej klasyfikacji odległości pomiędzy 2 i 3 oraz 3 i 4 w macierzy dystansów
def borders_2_3_4(dist_arr_classified, dist_arr, min_dist, b3, b4, base_vect, midpoints, max_ang=2, ang_bord=[14, 37.5], min_idx=0, print_logs=False):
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
    mask_dist_23 = (dist_arr > (b3 - 4) * min_dist) & (dist_arr < (b3 + 0.52) * min_dist)
    mask_all_23 = mask_23 & mask_dist_23 & mask_idx
    mask_dist_34 = (dist_arr > (b4 - 0.15) * min_dist) & (dist_arr < (b4 + 0.6) * min_dist)
    mask_all_34 = mask_34 & mask_dist_34 & mask_idx
    mask_dist_234 = (dist_arr > (b3 - 0.4) * min_dist) & (dist_arr < (b4 + 0.6) * min_dist)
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

    mask_2 = (ang_deg_0_90 < ang_bord[0]) | (ang_deg_0_90 > (90 - ang_bord[0]))
    mask_3 = ((ang_deg_0_90 >= ang_bord[0]) & (ang_deg_0_90 < ang_bord[1])) | ((ang_deg_0_90 > (90 - ang_bord[1])) & (ang_deg_0_90 <= (90 - ang_bord[0])))
    mask_4 = (ang_deg_0_90 >= ang_bord[1]) & (ang_deg_0_90 <= (90 - ang_bord[1]))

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
    new_dist_arr_classified[(mask_all_34 & mask_4 & ~mask_4_undoubt) | (mask_all_234 & mask_4_undoubt)] = 4

    return new_dist_arr_classified


# FUNKCJA do skutecznej klasyfikacji odległości pomiędzy 1 i 2
def borders_1_2(dist_arr_classified, dist_arr, min_dist, b2, base_vect, midpoints, tol=0.39, min_idx=0, print_logs=False):
    if print_logs:
        print("\nWejściowa macierz klas odległości (klas. 1, 2): \n")
        print(dist_arr_classified)
        print("\nWejściowa macierz odległości (klas. 1, 2): \n")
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
        print("\nWejściowa macierz odległości (klas. 0, 1): \n")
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


def hsv_to_cart(hsv):
    h, s, v = hsv
    ang = (h / 180.0) * (2 * np.pi)
    return [np.cos(ang) * s, np.sin(ang) * s, v]


tile_colors_strings_inv = {'W': TileColor.WHITE, 'G': TileColor.GREEN, 'R': TileColor.RED, 'B': TileColor.BLUE,
                               'O': TileColor.ORANGE, 'Y': TileColor.YELLOW}


def decide_color_knn(hsv_mean):
    hsv_mean_cart = hsv_to_cart(hsv_mean)
    sample = np.array(hsv_mean_cart).reshape(1, -1)
    color_pred = COLORS_KNN_MODEL.predict(sample)[0]
    color_pred = tile_colors_strings_inv[color_pred]
    return color_pred


def decide_color(hsv_mean):
    h, s, v = hsv_mean
    if 15 < s < 67 and 135 < v < 215:
        col = TileColor.WHITE
    elif (h <= 1 or h > 165) and s > 100 and v > 100:
        col = TileColor.RED
    elif 2 <= h < 21 and s > 80 and v > 100:
        col = TileColor.ORANGE
    elif 21 <= h < 40 and s > 65 and v > 100:
        col = TileColor.YELLOW
    elif 40 <= h < 85 and s > 80 and v > 60:
        col = TileColor.GREEN
    elif 90 <= h < 130 and s > 100 and v > 60:
        col = TileColor.BLUE
    else:
        print("Niepoprawna barwa: ", h, s, v)
        raise ValueError("Niepoprawny kolor")

    return col


def decide_color_str(color):
    if color == TileColor.WHITE:
        color_str = "W"
    elif color == TileColor.GREEN:
        color_str = "G"
    elif color == TileColor.RED:
        color_str = "R"
    elif color == TileColor.BLUE:
        color_str = "B"
    elif color == TileColor.ORANGE:
        color_str = "O"
    elif color == TileColor.YELLOW:
        color_str = "Y"
    else:
        raise ValueError("Niepoprawny kolor")

    return color_str


def detect_wall_fs(img_or_path, wall_deg=0, roi=None, print_logs=False, return_hsv_values=False,
                   print_all_segments_data=False, draw_imgs=False, print_time_data=False,
                   pred_cube_edge=41, pred_cube_ang=0, roi_size=165, read_params_from_file=False):

    if not read_params_from_file:
        # -------------- ZESTAW PARAMETRÓW WEJŚCIOWYCH SYSTEMU WIZYJNEGO ---------------

        # Filtr bilateralny
        bfilt_d = 9
        bfilt_sigma_color = 75
        bfilt_sigma_space = 75

        # Parametry segmentacji
        seg_scale = 100
        seg_sigma = 0.7
        seg_min_size = 60

        # Rozmiar przetwarzanego obrazu
        vs_img_size = 360

        # Filtr medianowy (dla obrazu z segmentami)
        medfilt_k = 9

        # Minimalny obwód konturu (ułamek krótszego wymiaru obrazu)
        min_peri = 0.2

        # Parametry do cv2.approxPolyDP (redukcja liczby węzłów konturów)
        appr_prec = 0.025       # Precyzja (ułamek obwodu konturu)
        appr_closed = False     # Czy kontur jest zamknięty?

        # Poszukiwanie konturów kwadratowych
        sq_area_eps = 0.35      # Maksymalny odchył pola powierzchni konturu od pola powierzchni jego bounding boxa, aby kontur uznać za prostokątny
        sq_dim_eps = 0.4        # Maksymalna różnica między szerokością i wysokością bounding boxa konturu, aby uznać go za kwadratowy (ułamek krótszego wymiaru bounding boxa)
        sq_min_area = 0.002     # Minimalne pole powierzchni konturu, aby uznać go za kafelek kostki - filtracja szumu (ułamek pola powierzchni obrazu)
        sq_inn_cont_k = 0.65    # Wielkość konturu wewnętrznego (do sprawdzenia poprawności barwy wewnątrz konturu)
        sq_rgb_std_max = 25     # Maksymalne odchylenie standardowe dowolnej składowej RGB dla uznania poprawności barwy

        # Grupowanie konturów
        group_min_dist = 800  # Minimalna odległość między kolejnymi polami konturów, aby utworzyć nową grupę

        # Usuwanie nadmiarowych konturów
        rem_max_dist = 15     # Maksymalny dystans między środkami ciężkości dwóch konturów zaklasyfikowanych jako kafelek kostki, aby uznać je za kontury reprezentujące ten sam kafelek

        # Poszukiwanie konturów niekwadratowych
        nonsq_max_area = 10000      # Maksymalne pole powierzchni konturu (większe kontury nie są zbiorem kafelków kostki, gdyż musiałyby zawierać np. zbyt wiele kafelków)
        nonsq_min_area_coef = 1.2   # Minimalne pole powierzchni konturu jako wielokrotność pola powierzchni pojedynczego kafelka (mniejsze kontury odpowiadają pojedynczym kafelkom, zatem powinny zostać znalezione już wcześniej - są odrzucane, aby nie powielić już znalezionych kafelków kostki)
        nonsq_edge_len_eps = 0.37   # Maksymalny średni odchył długości krawędzi konturu od wartości oczekiwanych
        nonsq_ang_eps = 11          # Maksymalne odchylenie standardowe zbioru kątów konturu od kątów 90/180/270 stopni (w stopniach)
        # Redukcja konturów niekwadratowych
        nonsq_red_dist_eps = 0.45   # Minimalna długość krawędzi konturu jako ułamek średniej długości krawędzi - wszystko poniżej jest ucinane
        nonsq_red_ang_eps = 0.3     # Minimalna różnica kąta w konturze od 180 stopni (w radianach) - kąt zbyt bliski półpełnemu sugeruje, że z dwóch sąsiednich krawędzi konturu można zrobić linię prostą

        nonsq_group_min_dist = 20   # Minimalna różnica długości krawędzi konturu, aby utworzyć nową grupę
        nonsq_inn_cont_k = 0.65     # Wielkość konturu wewnętrznego (do sprawdzenia poprawności barwy wewnątrz konturu)
        nonsq_l_std_max = 39        # Maksymalne odchylenie standardowe składowej L (jasności w przestrzeni LAB) dla uznania poprawności barwy
        nonsq_ab_std_max = 21       # Maksymalne odchylenie standardowe składowych A, B (w przestrzeni LAB) dla uznania poprawności barwy

        # Analiza właściwości segmentów
        regprop_min_area_coef = 0.0001   # Minimalne pole powierzchni segmentu do analizy (ułamek pola powierzchni obrazu)
        regprop_max_area = 10000         # Maksymalne pole powierzchni segmentu do analizy

        # Rekonstrukcja ścianki kostki
        rec_find_area_k = 1.75                      # Współczynnik regulujący promień obszaru wewnątrz którego nie mogą znaleźć się dwa środki kafelków (wówczas uznane są za środki tego samego kafelka); wyższa wartość -> mniejszy promień
        rec_improve_fact = 1.2                      # Współczynnik poprawki dla oszacowania minimalnej długości krawędzi kostki (wielokrotność szacowanej długości krawędzi kostki)
        rec_img_boundary_offset = 20                # Minimalna odległość środka kafelka od brzegu obrazu (cały kafelek musi znajdować się w obrazie)
        rec_max_iter = 250                          # Maksymalna liczba iteracji dla rekonstrukcji ścianki kostki
        rec_max_std = 1.3                           # Maksymalny odchył nachylenia krawędzi kafelka od mediany nachylenia dla wszystkich krawędzi jako wielokrotność odchylenia standardowego (średnie nachylenie jest szacowane wyłącznie na podstawie krawędzi nieodbiegających nadmiernie od reszty)
        rec_borders = [0, 1.23, 1.7, 2.22, 2.55]    # Współczynniki określające granice decyzyjne dla poszczególnych klas odległości w macierzy klas odległości (wielokrotność długości krawędzi kafelka)
        rec_max_incl_coef = 0.15                    # Współczynnik warunkujący wyznaczanie średniego kąta nachylenia kostki na podstawie kątów nachylenia znalezionych konturów kafelków lub na podstawie wstępnej kalibracji z narożnikami kostki zaznaczanymi przez użytkownika
        rec_rgb_std = 14                            # Maksymalne odchylenie standardowe dowolnej składowej RGB dla uznania poprawności barwy (przy rekonstrukcji)
        rec_diff_6_coef = 0.15                      # Współczynnik skalowania wektora używanego do przewidywania położenia poszukiwanego środka kafelka - jeżeli przewidywane położenia środków kafelków nie spełniają wymaganych warunków (np. nie trafiliśmy w środek kafelka, ale jego brzeg), wówczas próba znalezienia jest ponawiana z dłuższym/krótszym wektorem)
        rec_char_min_dist_coef = 1                  # Współczynnik warunkujący jak daleko od środka wyznaczane są punkty charakterystyczne kafelka
        rec_char_6_min_dist_coef = 0.8              # Współczynnik warunkujący jak daleko od środka wyznaczane są punkty charakterystyczne kafelka (przy rekonstrukcji na podstawie 6 kafelków)
        rec_6_both_opt_max_std = 300                # Maksymalna suma odchyleń standardowych poszczególnych składowych RGB dla zbioru pikseli wewnątrz potencjalnych kafelków kostki (powyżej tej wartości odrzucane są obie potencjalne krawędzie i estymowane są nowe ich położenia)
        rec_6_max_iter = 10                         # Maksymalna liczba iteracji dla próby poszukiwania nowych krawędzi kostki w przypadku, gdy odrzucono obie opcje
        rec_light_bg = True                         # Czy tło jest silnie jasne (True: brak pewności, czy biały kolor wewnątrz konturu reprezentuje kafelek kostki)

        # Szacowanie położenia kafelków - klasyfikacji w macierzy klas dystansów
        bord_2_3_4 = [14, 37.5]     # Kąty odpowiadające granicom decyzyjnym dla odległości klasy 2, 3 i 4 w macierzy dystansów
        bord_2_3_4_max_ang = 2      # Maksymalne odchylenie kąta od wartości oczekiwanej dla danej klasy, aby zaklasyfikować wektor między środkami wyłącznie na bazie kąta (w przeciwnym razie klasyfikacja odbywa się zarówno na podstawie kąta, jak i odległości)
        bord_1_2_tol = 0.39         # Tolerancja dla współczynnika równoległości/prostopadłości krawędzi łączącej środki warunkująca zaliczenie wektora między nimi do klasy 2 (przekroczenie tolerancji -> klasa 1)
        bord_0_1_tol = 0.39         # Tolerancja dla współczynnika równoległości/prostopadłości krawędzi łączącej środki warunkująca zaliczenie wektora między nimi do klasy 0 (przekroczenie tolerancji -> klasa 1)

        # Bounding box
        bbox_size = 0.9             # Rozmiar konturu kwadratu zawierającego nowe, zaktualizowane środki (jako ułamek rozmiaru bounding boxa dla wszystkich 9 znalezionych środków)

        # Kolory
        col_char_edge_len = 0.25	# Współczynnik określający odległość punktów charakterystycznych kafelków od ich środków (kontekst punktów charakterystycznych jest wykorzystywany do wyznaczenia barwy kafelka)

    else:
        with open('vs_params.json', 'r') as f:
            vs_input_data = json.load(f)

        bfilt_d = vs_input_data["bfilt_d"]
        bfilt_sigma_color = vs_input_data["bfilt_sigma_color"]
        bfilt_sigma_space = vs_input_data["bfilt_sigma_space"]
        seg_scale = vs_input_data["seg_scale"]
        seg_sigma = vs_input_data["seg_sigma"]
        seg_min_size = vs_input_data["seg_min_size"]
        vs_img_size = vs_input_data["vs_img_size"]
        medfilt_k = vs_input_data["medfilt_k"]
        min_peri = vs_input_data["min_peri"]
        appr_prec = vs_input_data["appr_prec"]
        appr_closed = vs_input_data["appr_closed"]
        sq_area_eps = vs_input_data["sq_area_eps"]
        sq_dim_eps = vs_input_data["sq_dim_eps"]
        sq_min_area = vs_input_data["sq_min_area"]
        sq_inn_cont_k = vs_input_data["sq_inn_cont_k"]
        sq_rgb_std_max = vs_input_data["sq_rgb_std_max"]
        group_min_dist = vs_input_data["group_min_dist"]
        rem_max_dist = vs_input_data["rem_max_dist"]
        nonsq_max_area = vs_input_data["nonsq_max_area"]
        nonsq_min_area_coef = vs_input_data["nonsq_min_area_coef"]
        nonsq_edge_len_eps = vs_input_data["nonsq_edge_len_eps"]
        nonsq_ang_eps = vs_input_data["nonsq_ang_eps"]
        nonsq_red_dist_eps = vs_input_data["nonsq_red_dist_eps"]
        nonsq_red_ang_eps = vs_input_data["nonsq_red_ang_eps"]
        nonsq_group_min_dist = vs_input_data["nonsq_group_min_dist"]
        nonsq_inn_cont_k = vs_input_data["nonsq_inn_cont_k"]
        nonsq_l_std_max = vs_input_data["nonsq_l_std_max"]
        nonsq_ab_std_max = vs_input_data["nonsq_ab_std_max"]
        regprop_min_area_coef = vs_input_data["regprop_min_area_coef"]
        regprop_max_area = vs_input_data["regprop_max_area"]
        rec_find_area_k = vs_input_data["rec_find_area_k"]
        rec_improve_fact = vs_input_data["rec_improve_fact"]
        rec_img_boundary_offset = vs_input_data["rec_img_boundary_offset"]
        rec_max_iter = vs_input_data["rec_max_iter"]
        rec_max_std = vs_input_data["rec_max_std"]
        rec_borders = vs_input_data["rec_borders"]
        rec_max_incl_coef = vs_input_data["rec_max_incl_coef"]
        rec_rgb_std = vs_input_data["rec_rgb_std"]
        rec_diff_6_coef = vs_input_data["rec_diff_6_coef"]
        rec_char_min_dist_coef = vs_input_data["rec_char_min_dist_coef"]
        rec_char_6_min_dist_coef = vs_input_data["rec_char_6_min_dist_coef"]
        rec_6_both_opt_max_std = vs_input_data["rec_6_both_opt_max_std"]
        rec_6_max_iter = vs_input_data["rec_6_max_iter"]
        rec_light_bg = vs_input_data["rec_light_bg"]
        bord_2_3_4 = vs_input_data["bord_2_3_4"]
        bord_2_3_4_max_ang = vs_input_data["bord_2_3_4_max_ang"]
        bord_1_2_tol = vs_input_data["bord_1_2_tol"]
        bord_0_1_tol = vs_input_data["bord_0_1_tol"]
        bbox_size = vs_input_data["bbox_size"]
        col_char_edge_len = vs_input_data["col_char_edge_len"]

    if print_time_data or print_logs:
        ts = time.time()
        ts_seg = time.time()

    # Wczytanie obrazu z pliku lub bezpośrednie pobranie obrazu (w formacie np.array)
    if isinstance(img_or_path, str):
        img = cv2.imread(img_or_path)
    elif isinstance(img_or_path, np.ndarray):
        img = img_or_path
    else:
        raise TypeError("Niepoprawny typ argumentu 1.: Akceptowane typy to string (ścieżka do pliku z obrazem) "
                        "lub numpy.ndarray (obraz)")

    if isinstance(roi, List):
        if len(roi) == 4:
            y_start, y_end = roi[:2]
            x_start, x_end = roi[2:]
            if y_start < y_end and x_start < x_end:
                h, w, _ = img.shape
                img = img[int(h * y_start):int(h * y_end), int(w * x_start):int(w * x_end)]

    new_size = vs_img_size
    img = cv2.resize(img, (new_size, int(new_size * (img.shape[0] / img.shape[1]))))
    if print_logs:
        print(f"Rozmiar obrazu (po przeskalowaniu): {img.shape}\n")

    img_bfilt = cv2.bilateralFilter(img, bfilt_d, bfilt_sigma_color, bfilt_sigma_space)

    img_LAB = cv2.cvtColor(img_bfilt, cv2.COLOR_BGR2LAB)
    img_HSV = cv2.cvtColor(img_bfilt, cv2.COLOR_BGR2HSV)
    img_RGB = cv2.cvtColor(img_bfilt, cv2.COLOR_BGR2RGB)

    segments = felzenszwalb(img_LAB, scale=seg_scale, sigma=seg_sigma, min_size=seg_min_size)
    segmented_img = label2rgb(segments, img_bfilt, kind='avg')

    if print_logs:
        print("------------------- SEGMENTACJA -------------------")
        print(f"Liczba wykrytych obszarów (segmentów): {np.max(segments) + 1}")

    segments = segments.astype(np.uint8)
    segments = cv2.medianBlur(segments, medfilt_k)

    h = (segments[:-1, :] != segments[1:, :])
    v = (segments[:, :-1] != segments[:, 1:])

    if print_time_data or print_logs:
        te_seg = time.time()
        ts_fcont = time.time()

    edges = np.bitwise_or(h[:, :-1], v[:-1, :])
    edges = edges.astype(np.uint8) * 255

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    new_contours = []
    new_contours_perimeters = []

    if print_time_data or print_logs:
        te_fcont = time.time()
        ts_peri = time.time()

    min_perimeter = int(min_peri * np.min(edges.shape))
    i = 0
    for c in contours:
        perimeter = cv2.arcLength(c, appr_closed)
        if perimeter >= min_perimeter:
            c_simpler = cv2.approxPolyDP(c, appr_prec * perimeter, appr_closed)
            new_contours.append(c_simpler)
            new_contours_perimeters.append(perimeter)
        i += 1

    # Animacja poszczególnych konturów
    # img_with_contours_animated = img.copy()
    # for nc in new_contours:
    #     draw_contour(img_with_contours_animated, nc)
    #     cv2.imshow("Kontury", img_with_contours_animated)
    #     cv2.waitKey(1000)

    if print_logs:
        img_with_contours = img.copy()
        cv2.drawContours(img_with_contours, new_contours, -1, (255, 255, 255), 3)

    if print_logs:
        print("Liczba konturów po odfiltrowaniu najkrótszych: ", len(new_contours))

    # img_cont_before = img.copy()
    # img_cont_after = img.copy()

    if print_time_data or print_logs:
        te_peri = time.time()
        ts_square = time.time()

    square_contours = []
    square_contours_areas = []
    img_square_cont = img.copy()

    if print_logs:
        print("\n\n\n-------- POSZUKIWANIE KONTURÓW KWADRATOWYCH -------")

    for c in new_contours:
        cond, cont_area = is_square_and_color_correct(c, img_HSV, img_bfilt, dim_eps=sq_dim_eps, area_eps=sq_area_eps,
                min_area=sq_min_area, sq_inn_cont_k=sq_inn_cont_k, sq_rgb_std_max=sq_rgb_std_max, light_bg=rec_light_bg,
                                                      print_logs=print_logs)
        if cond:
            square_contours.append(c)
            square_contours_areas.append(cont_area)
            # draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
            # cv2.imshow("Kwadraty", img_square_cont)
            # cv2.waitKey(1000)

    if print_time_data or print_logs:
        te_square = time.time()
        ts_group = time.time()

    square_contours_grouped = group_by_area(square_contours, square_contours_areas, group_min_dist)
    if print_logs:
        print("\n\n------- GRUPOWANIE KONTURÓW -------")
        print("\nLiczba konturów po pogrupowaniu: ", len(square_contours_grouped))
        print("\nKontury po pogrupowaniu: \n", square_contours_grouped)

    # for c, _ in square_contours_grouped:
    #     draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
    #     cv2.imshow("Kwadraty", img_square_cont)
    #     cv2.waitKey(1000)

    if len(square_contours_grouped) > 0:
        square_contours_grouped, mids_1, dist_arr = remove_duplicate_contours(square_contours_grouped,
                                                                max_dist=rem_max_dist, print_logs=print_logs)

        if len(mids_1) > 1:
            area_mean = 0
            for _, area in square_contours_grouped:
                area_mean += area
            area_mean /= len(square_contours_grouped)
            edge_len = np.sqrt(area_mean)
        else:
            edge_len = (pred_cube_edge * (vs_img_size / roi_size)) / 3.0
            area_mean = edge_len ** 2
    else:
        edge_len = (pred_cube_edge * (vs_img_size / roi_size)) / 3.0
        area_mean = edge_len ** 2
        mids_1 = []

    if print_logs:
        print("\nSzacowane średnie pole kafelka: ", area_mean)
        print("Szacowana długość krawędzi kafelka: ", edge_len)

    if print_logs and draw_imgs:
        for c, _ in square_contours_grouped:
            draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
            cv2.imshow("Kwadraty", img_square_cont)
            cv2.waitKey(1)

    if print_time_data or print_logs:
        te_group = time.time()
        ts_nonsq = time.time()

    if print_logs:
        print("\n\n----- POSZUKIWANIE KONTURÓW INNYCH NIŻ KWADRATOWE -----")

    lost_contours, lost_contours_edges, lost_contours_angles = find_lost_contours(new_contours, square_contours_grouped,
                        len(mids_1), img_HSV, img_bfilt, img_LAB, edge_approx=edge_len, max_area=nonsq_max_area,
                        edge_len_eps=nonsq_edge_len_eps, ang_eps=nonsq_ang_eps, min_area_coef=nonsq_min_area_coef,
                        nonsq_red_dist_eps=nonsq_red_dist_eps, nonsq_red_ang_eps=nonsq_red_ang_eps,
                        nonsq_group_min_dist=nonsq_group_min_dist, nonsq_inn_cont_k=nonsq_inn_cont_k,
                        nonsq_l_std_max=nonsq_l_std_max, nonsq_ab_std_max=nonsq_ab_std_max, light_bg=rec_light_bg,
                                                                                  print_logs=print_logs)

    if print_logs:
        print("\nKrawędzie konturów: ", lost_contours_edges)
        print("Kąty konturów: ", lost_contours_angles)

    mids_1 = [(mid.astype(int)) for mid in mids_1]
    mids_2 = mids_from_group_of_square_contours(lost_contours, lost_contours_edges, lost_contours_angles,
                                                edge_len, print_logs=print_logs)

    mids_2 = [[mid[0], mid[1]] for mid in mids_2]
    mids_detected = mids_1 + mids_2

    if print_time_data or print_logs:
        te_nonsq = time.time()
        ts_segprop = time.time()

    if print_logs:
        if draw_imgs:
            draw_mids(mids_detected, img_square_cont)

        print("\nŚrodki na podstawie konturów: ")

        for mid in mids_detected:
            print(f"[{mid[0]}, {mid[1]}]")
        print("")

        if draw_imgs:
            for c in lost_contours:
                draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
                cv2.imshow("Kwadraty", img_square_cont)
                cv2.waitKey(1)

            segmented_img_with_conts_mids = segmented_img.copy()
            draw_mids(mids_detected, segmented_img_with_conts_mids)
            for c in lost_contours:
                draw_contour(segmented_img_with_conts_mids, c, color=(255, 255, 255), thickness=2)
                cv2.imshow("Srodki przed rekonstrukcją", segmented_img_with_conts_mids)
                cv2.waitKey(1)

            img_with_all_contours = img.copy()
            for c in new_contours:
                draw_contour(img_with_all_contours, c)
                cv2.imshow("Kontury (wszystkie)", img_with_all_contours)
                cv2.waitKey(1)

    mids_mid = np.mean(mids_detected, axis=0)
    regions = regionprops(segments)
    segments_cube = []

    if print_logs:
        print("\nSegment kafelka + liczba pikseli (pole): ")

    for mid in mids_detected:
        segment = segments[mid[1], mid[0]]
        segments_cube.append(segment)
        mask = segments == segment
        mask_sum = np.sum(mask)
        if print_logs:
            print(segment, ": ", mask_sum)

    mids_segments = []
    mids_dict = {}

    for pr in regions:
        if (regprop_min_area_coef * img.shape[0] * img.shape[1]) < pr.area < regprop_max_area:
            if print_logs and print_all_segments_data:
                print(f"\nNumer segment: {pr.label}")
                print(f"Powierzchnia: {pr.area} px")
                print(f"Środek: {pr.centroid}")
                print(f"Bounding box: {pr.bbox}")

            dist = np.linalg.norm((int(pr.centroid[1]), int(pr.centroid[0])) - mids_mid)
            if print_logs and print_all_segments_data:
                print(f"Dystans: {dist}")

            if pr.label in segments_cube:
                mids_segments.append([int(pr.centroid[1]), int(pr.centroid[0])])
                mids_dict[pr.label] = [int(pr.centroid[1]), int(pr.centroid[0])]

    if print_logs:
        print("\nŚrodki segmentów: ", mids_segments)
        if draw_imgs:
            draw_mids(mids_segments, segmented_img)
            cv2.imshow("Segmenty + srodki: ", segmented_img)
            cv2.waitKey(1)

    segments_cube = np.array(segments_cube)
    segments_checked = []
    for seg in segments_cube:
        if np.sum(segments_cube == seg) > 1 and seg not in segments_checked:
            mid_seg =  mids_dict[seg]
            ind = np.argwhere(segments_cube == seg)
            mids_to_replace = np.array(mids_detected)[ind]
            mids_to_replace_mid = np.mean(mids_to_replace, axis=0)
            offset = mid_seg - mids_to_replace_mid
            new_mids = mids_to_replace.copy()
            new_mids = new_mids + offset
            if print_logs:
                print("\nWyliczony offset: ", offset)
                print("Środki do przesunięcia: ", mids_to_replace)
                print("Środek docelowy: ", mid_seg)
                print("Środek docelowy: ", mid_seg)
                print("Przesunięte środki: ", new_mids)
            mids_segments.remove(mid_seg)
            new_mids = [list(mid[0].astype(int)) for mid in new_mids]
            mids_segments.extend(new_mids)
            segments_checked.append(seg)

    if print_logs:
        print("\n\nNowe środki: ", mids_segments)
        print("")

    if print_time_data or print_logs:
        te_segprop = time.time()
        ts_rec = time.time()

    square_contours_4_nodes = []
    for contour in square_contours:
        square_contours_4_nodes.append(extract_square(contour))

    # cv2.waitKey(0)
    if len(square_contours_4_nodes) > 0:
        all_mids, dir_vect = recover_lost_squares_fs(mids_segments, square_contours_4_nodes, img_bfilt, img_HSV,
                                                     img_RGB, edge_len, print_logs=print_logs,
                                                     find_area_k=rec_find_area_k,
                                                     improve_fact=rec_improve_fact,
                                                     img_boundary_offset=rec_img_boundary_offset,
                                                     max_iter=rec_max_iter, max_std=rec_max_std,
                                                     rec_max_incl_coef=rec_max_incl_coef,
                                                     rec_rgb_std=rec_rgb_std, rec_diff_6_coef=rec_diff_6_coef,
                                                     rec_char_min_dist_coef=rec_char_min_dist_coef,
                                                     rec_6_max_iter=rec_6_max_iter,
                                                     rec_char_6_min_dist_coef=rec_char_6_min_dist_coef,
                                                     rec_borders=rec_borders,
                                                     rec_6_both_opt_max_std=rec_6_both_opt_max_std,
                                                     bord_2_3_4=bord_2_3_4,
                                                     bord_2_3_4_max_ang=bord_2_3_4_max_ang, bord_1_2_tol=bord_1_2_tol,
                                                     bord_0_1_tol=bord_0_1_tol, light_bg=rec_light_bg)
    elif len(lost_contours) > 0:
        all_mids, dir_vect = recover_lost_squares_fs(mids_segments, lost_contours, img_bfilt, img_HSV,
                                                     img_RGB, edge_len, print_logs=print_logs,
                                                     find_area_k=rec_find_area_k,
                                                     improve_fact=rec_improve_fact,
                                                     img_boundary_offset=rec_img_boundary_offset,
                                                     max_iter=rec_max_iter, max_std=rec_max_std,
                                                     rec_max_incl_coef=rec_max_incl_coef,
                                                     rec_rgb_std=rec_rgb_std, rec_diff_6_coef=rec_diff_6_coef,
                                                     rec_char_min_dist_coef=rec_char_min_dist_coef,
                                                     rec_6_max_iter=rec_6_max_iter,
                                                     rec_char_6_min_dist_coef=rec_char_6_min_dist_coef,
                                                     rec_borders=rec_borders,
                                                     rec_6_both_opt_max_std=rec_6_both_opt_max_std,
                                                     bord_2_3_4=bord_2_3_4,
                                                     bord_2_3_4_max_ang=bord_2_3_4_max_ang, bord_1_2_tol=bord_1_2_tol,
                                                     bord_0_1_tol=bord_0_1_tol, light_bg=rec_light_bg)
    else:
        raise Exception("Nie znaleziono konturu żadnego kafelka")

    if print_time_data or print_logs:
        te_rec = time.time()
        ts_bbox = time.time()

    if dir_vect[1] < dir_vect[0]:
        dir_vect = [dir_vect[1], -dir_vect[0]]
    cube_ang = np.arctan2(dir_vect[1], dir_vect[0])
    if print_logs:
        print("\nWektor kierunku ułożenia kostki: ", dir_vect)
        print("\nKąt obrotu kostki: ", cube_ang)

    all_mids = update_mid_points_locations_through_bounding_box(all_mids, cube_ang, size=bbox_size)

    if print_logs and draw_imgs:
        img_final = img_bfilt.copy()
        draw_mids(all_mids, img_final)
        cv2.imshow("Srodki kafelkow: ", img_final)
        cv2.waitKey(1)

    all_mids = all_mids[sort_by_y(all_mids)]
    all_mids_sorted = []
    for i in range(0, 9, 3):
        mids_in_row = all_mids[i:(i+3)]
        mids_in_row = mids_in_row[sort_by_x(mids_in_row)]
        all_mids_sorted.extend(mids_in_row)

    if print_time_data or print_logs:
        te_bbox = time.time()
        ts_col = time.time()

    if print_logs:
        print("\nZnalezione środki wszystkich kafelków: ")
        for mid in all_mids_sorted:
            print(mid)
        if draw_imgs:
            img_with_colors_detected = img_bfilt.copy()
        print("\n -------- BARWY KAFELKÓW -------- \n")

    tile_colors = []
    hsv_mean_list = []
    for mid in all_mids_sorted:
        char_points = char_square_points_from_center(mid, edge_len * col_char_edge_len)
        hsv_mean, _ = colors_mean_std_in_circuit(img_HSV, char_points)
        hsv_mean = [int(el) for el in hsv_mean]
        hsv_mean_list.append(hsv_mean)
        color = decide_color_knn(hsv_mean)
        tile_colors.append(color)
        if print_logs:
            h, s, v = hsv_mean
            print(f"[{int(h)}, {int(s)}, {int(v)}],      {color}")
            if draw_imgs:
                color_str = decide_color_str(color)
                cv2.putText(img_with_colors_detected, color_str, (int(mid[0] - 10), int(mid[1] + 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, [0, 0, 0], 2)

    if return_hsv_values:
        return hsv_mean_list

    if print_logs and draw_imgs:
        cv2.imshow("Kolory", img_with_colors_detected)
        cv2.waitKey(1)

    if print_logs:
        print("\nLista kolorów (przed obróceniem ścianki - widok bezpośrednio z kamery):")
        print(tile_colors)
    tile_colors = rotate_wall(tile_colors, wall_deg)
    if print_logs:
        print("\nLista kolorów (po obróceniu ścianki):")
        print(tile_colors)

    if print_time_data or print_logs:
        te_col = time.time()
        te = time.time()
        print("\n\nCzas detekcji : ", te - ts, " s")
        print("\n---- Poszczególne etapy ----")
        print("Etap 1. (skalowanie + segmentacja + filtry): ", te_seg - ts_seg, " s")
        print("Etap 2. (poszukiwanie konturów): ", te_fcont - ts_fcont, " s")
        print("Etap 3. (filtracja krótkich konturów): ", te_peri - ts_peri, " s")
        print("Etap 4. (poszukiwanie konturów kwadratowych): ", te_square - ts_square, " s")
        print("Etap 5. (grupowanie konturów + redukcja duplikatów): ", te_group - ts_group, " s")
        print("Etap 6. (poszukiwanie konturów niekwadratowych): ", te_nonsq - ts_nonsq, " s")
        print("Etap 7. (analiza w oparciu o właściwości segmentów): ", te_segprop - ts_segprop, " s")
        print("Etap 8. (rekonstrukcja ścianki kostki): ", te_rec - ts_rec, " s")
        print("Etap 9. (bounding box + sortowanie środków): ", te_bbox - ts_bbox, " s")
        print("Etap 10. (przypisanie koloru kafelkom): ", te_col - ts_col, " s")
        print("")

    if isinstance(img_or_path, str):
        print("------------------")
        print(img_or_path)
        print("------------------")
    if print_logs and draw_imgs:
        cv2.waitKey(0)

    return tile_colors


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


def prepare_before_start(pipeline):
    global cube_points
    cube_points = []

    def draw_roi(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(cube_points) < 4:
            cube_points.append((x, y))
            print(f"Dodano punkt nr {len(cube_points)}: ({x}, {y})")

    frames = pipeline.wait_for_frames()
    col_frame = frames.get_color_frame()
    if not col_frame or col_frame is None:
        raise Exception("Błąd frames.get_color_frame()")

    frame = np.asanyarray(col_frame.get_data())

    cv2.namedWindow("Przygotowanie systemu wizyjnego")
    cv2.setMouseCallback("Przygotowanie systemu wizyjnego", draw_roi)
    print("Zaznacz narożniki ścianki kostki (po kolei)...")

    while True:
        img_prepare = frame.copy()
        for point in cube_points:
            cv2.circle(img_prepare, (point[0], point[1]), 5, (255, 0, 0), -1)

        cv2.imshow("Przygotowanie systemu wizyjnego", img_prepare)
        key = cv2.waitKey(1)
        if len(cube_points) == 4 or key == 27:   # Oczekiwanie na zaznaczenie 4 punktów lub klawisz Esc
            break

    cv2.destroyAllWindows()

    cube_edges = []
    for i in range(4):
        p1 = np.array(cube_points[i % 4])
        p2 = np.array(cube_points[(i + 1) % 4])
        cube_edges.append(np.linalg.norm(p2 - p1))

    diff = np.array(cube_points[1]) - np.array(cube_points[0])
    cube_edge_mean = np.mean(np.array(cube_edges))
    cube_edge_ang = np.degrees(np.arctan2(diff[1], diff[0]))

    x_cent = int(np.mean(np.array(cube_points)[:, 0]))
    y_cent = int(np.mean(np.array(cube_points)[:, 1]))
    roi_size = int(cube_edge_mean * 4)

    x_left = x_cent - roi_size // 2
    y_top = y_cent - roi_size // 2
    x_right = x_cent + roi_size // 2
    y_down = y_cent + roi_size // 2

    cube_roi = (x_left, y_top, x_right - x_left, y_down - y_top)

    print("Wybrane ROI: ", cube_roi)
    print("Średnia długość krawędzi kostki: ", cube_edge_mean)
    print("Kąt nachylenia kostki: ", cube_edge_ang)

    return cube_roi, cube_edge_mean, cube_edge_ang


def scan_wall_with_cam(pipeline, walls_scanned, wall_deg_list, cam_roi, cube_edge, cube_angle):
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

        # # -> konwersja klatki wideo na format macierzy Numpy
        frame = np.asanyarray(col_frame.get_data())

        # y_up_offset = 170
        # y_down_offset = -30
        # x_left_offset = 60
        # x_right_offset = 110
        # zoom = 6.0

        # # -> wybranie ROI (Region of Interest)
        h, w, _ = frame.shape
        cam_x, cam_y, cam_width, cam_height = cam_roi

        start_x = int(cam_x)
        end_x = int(cam_x + cam_width)
        start_y = int(cam_y)
        end_y = int(cam_y + cam_height)

        # start_y, end_y = int(h / 2 - y_up_offset), int(h / 2 + y_down_offset)
        # start_x, end_x = int(w / 2 - x_left_offset), int(w / 2 + x_right_offset)

        frame_cut = frame[start_y:end_y, start_x:end_x]

        frame_size = 360
        frame_detailed = cv2.resize(frame_cut, (frame_size, frame_size), interpolation=cv2.INTER_CUBIC)
        # frame_detailed = cv2.resize(frame_cut, (0, 0), fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

        # # -> zapis skanowanego obrazu do pliku (opcjonalny)
        random_nr = random.randint(70000, 100000)
        # temp_file_name = f"cam_images/wall_{walls_scanned}.jpg"
        temp_file_name = f"cam_images/wall_{random_nr}.jpg"
        cv2.imwrite(temp_file_name, frame_detailed)

        print(f"Analiza ścianki nr: {walls_scanned}")

        # --------- PODLĄD NA KAMERZE ---------
        # cv2.imshow("Obraz z kamery: ", frame_detailed)
        # cv2.waitKey(1)
        try:
            colors = detect_wall_fs(frame_detailed, wall_deg=wall_deg_list[walls_scanned], pred_cube_edge=cube_edge,
                                    pred_cube_ang=cube_angle, roi_size=cam_roi[2], read_params_from_file=True)
            print(f"Zeskanowano ściankę nr: {walls_scanned}\n")
            glob_tiles_list.append(colors)
            return True
        except Exception as e:
            print(f"Błąd analizy: {e}\n")
        act_time = time.time()
    print("Maksymalny czas dostępny na skanowanie upłynął")

    colors_str = input("Wprowadź wektor barw ścianki kostki ręcznie: ")
    allowed_chars = set("WGRBOY")
    if len(colors_str) == 9 and set(colors_str).issubset(allowed_chars):
        colors_tc = [tile_colors_strings_inv[col] for col in colors_str]
        glob_tiles_list.append(colors_tc)
        return True
    else:
        raise Exception("Niepoprawny string wektora barw ścianki kostki")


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


# # ------------------------------- TEST DLA WSZYSTKICH OBRAZÓW ---------------------------------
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
#         i1 = detect_wall_fs(f"all_photos/{i}.jpg", 0, roi=roi, print_logs=True,
#                             print_time_data=True, draw_imgs=True, read_params_from_file=True)
