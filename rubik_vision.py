import cv2
import numpy as np
from scipy.stats import circstd, circmean

from tile_color import TileColor

from typing import List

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
def check_square_and_color(vertices, img_hsv, img_rgb, eps=0.05, calculations_known=False, basic_conditions=True, prev_calcs=None, print_log=False, draw_img=False, img_to_draw=None):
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
        edge_too_short = (edge_mean <= 0.06 * img_hsv.shape[0])
        edge_too_long = (max(edges_list) > 0.3 * min(img_hsv.shape[:1]))
        longer_shorter_edge_diff = (max(edges_list) > 2 * min(edges_list))
        if edge_too_short or edge_too_long or longer_shorter_edge_diff:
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


def check_color_uniformity(col_std, r_std_max=15, g_std_max=15, b_std_max=15):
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

    # col_max = list(np.max(colors, axis=0))
    # col_min = list(np.min(colors, axis=0))
    # h_max = np.max(np.abs(colors[:, 0].astype(np.int16) - 90), axis=0)
    # h_min = np.min(np.abs(colors[:, 0].astype(np.int16) - 90), axis=0)
    # col_max[0] = h_max
    # col_min[0] = h_min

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
    # col_max = list(np.max(colors, axis=0).astype('int'))
    # col_min = list(np.min(colors, axis=0).astype('int'))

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
        print("Niepoprawny kąt obrotu")
        return
    return new_tile_colors


# FUNKCJA służąca do grupowania konturów pod względem ich obwodu
#   Zadaniem funkcji jest pogrupowanie konturów znalezionych funkcją cv2.findContours, tak aby
#   następnie odfiltrować te zbyt małe, aby odpowiadały kafelkom kostki (szum) oraz wyeliminować
#   te zbyt duże - mechenizm podobny do klasteryzacji
# WEJŚCIA:
#   -> Lista wszystkich konturów wejściowych
#   -> Parametr określający minimalną odległość między punktami, aby utworzyć nową grupę/klaster
#      Wszystkie punkty leżące w odległości mniejszej od siebie niż min_diff są włączane do
#      tej samej grupy/klastra
# WYJŚCIA:
#   -> Lista stworzonych grup/klastrów konturów (w postaci pary: indeks konturu, obwód konturu)
def group_contour_perimeters(contours, min_diff):
    def sort_func(lst):
        return lst[1]

    contours_sorted = sorted(contours, key=sort_func)
    groups = [[contours_sorted[0]]]

    for idx, val in contours_sorted[1:]:
        last_val = groups[-1][-1][1]
        if val - last_val <= min_diff:
            groups[-1].append((idx, val))
        else:
            groups.append([(idx, val)])
    return groups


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
            (s < 65 and v > 135) or
            ((h < 1 or h > 165) and s > 100 and v > 100) or
            (1 <= h < 21 and s > 100 and v > 100) or
            (21 <= h < 40 and s > 80 and v > 100) or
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
def borders_2_3_4(dist_arr_classified, dist_arr, min_dist, b3, b4, base_vect, midpoints, tol, min_idx=0):
    new_dist_arr_classified = dist_arr_classified.copy()
    rows, cols = np.indices(new_dist_arr_classified.shape)
    mask_idx = (rows >= min_idx) & (cols >= min_idx)
    mask_23 = (new_dist_arr_classified == 2) | (new_dist_arr_classified == 3)
    mask_34 = (new_dist_arr_classified == 3) | (new_dist_arr_classified == 4)
    mask_dist_23 = (dist_arr > (b3 - 0.15) * min_dist) & (dist_arr < (b3 + 0.15) * min_dist)
    mask_all_23 = mask_23 & mask_dist_23 & mask_idx
    mask_dist_34 = (dist_arr > (b4 - 0.15) * min_dist) & (dist_arr < (b3 + 0.8) * min_dist)
    mask_all_34 = mask_34 & mask_dist_34 & mask_idx

    check_vect = midpoints[:, np.newaxis, :] - midpoints[np.newaxis, :, :]
    len_vb = np.sqrt(base_vect[0]**2 + base_vect[1]**2)
    len_vc = np.linalg.norm(check_vect, axis=2)
    len_vc[len_vc == 0] = 1.0
    vb = np.array([base_vect[0]/len_vb, base_vect[1]/len_vb])
    vc = check_vect / len_vc[:, :, np.newaxis]

    check_perpendicular = vb[0] * vc[:, :, 0] + vb[1] * vc[:, :, 1]
    check_parallel = vb[0] * vc[:, :, 1] - vb[1] * vc[:, :, 0]
    ang_rad = np.arctan2(check_parallel, check_perpendicular)

    is_perpendicular = np.abs(check_perpendicular) <= tol
    is_parallel = np.abs(check_parallel) <= tol
    is_ang_45_degrees = (((np.pi/4 + 2*tol) >= np.abs(np.pi/2 - np.abs(ang_rad))) & (np.abs(np.pi/2 - np.abs(ang_rad)) >= (np.pi/4 - 2*tol)))
    np.fill_diagonal(is_ang_45_degrees, True)

    mask_res_23 = is_perpendicular | is_parallel
    mask_res_34 = is_ang_45_degrees

    new_dist_arr_classified[mask_all_23 & mask_res_23] = 2
    new_dist_arr_classified[(mask_all_23 & ~mask_res_23) | (mask_all_34 & ~mask_res_34)] = 3
    new_dist_arr_classified[mask_all_34 & mask_res_34] = 4
    return new_dist_arr_classified



# FUNKCJA do skutecznej klasyfikacji odległości pomiędzy 1 i 2
def borders_1_2(dist_arr_classified, dist_arr, min_dist, b2, base_vect, midpoints, tol, min_idx=0):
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

    new_dist_arr_classified[mask_all & mask_res] = 2
    new_dist_arr_classified[mask_all & ~mask_res] = 1
    return new_dist_arr_classified



# FUNKCJA do skutecznej klasyfikacji odległości pomiędzy 1 i 2
def borders_0_1(dist_arr_classified, dist_arr, min_dist, b1, base_vect, midpoints, tol, min_idx=0):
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

    new_dist_arr_classified[mask_all & mask_res] = 0
    new_dist_arr_classified[mask_all & ~mask_res] = 1
    return new_dist_arr_classified



# FUNKCJA umożliwiająca wyświetlenie wielu obrazów w jednym oknie o zadanym rozmiarze
def disp_all_imgs_in_window(list_imgs, win_size=(2,5)):
    def to_bgr(img):
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img

    for img in list_imgs:
        img = to_bgr(img)

    target_size = (280, 280)
    list_imgs = [cv2.resize(img, target_size) for img in list_imgs]

    rows_nr, cols_nr = win_size
    rows = []
    for i in range(rows_nr):
        rows.append(np.hstack(list_imgs[(cols_nr * i):(cols_nr * (i+1))]))
    grid_image = np.vstack(rows)

    return grid_image


# FUNKCJA do rekonstrukcji siatki kostki
def recover_lost_squares(mid_points, contours, img, im_HSV, img_rgb, edge_length, find_area_k=1.75, print_logs=False, improve_fact=1.2):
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
            min_dist *= 1.2     # korekta wynikajaca z faktu, że aproksymacja długością krawędzi konturu jest
                                         # zaniżona (gdyż wskutek operacji upraszczania konturów, te mają rozmiar
                                         # zawsze mniejszy od rozmiaru kafelka)
        max_dist = int(max(dist_sorted[dist_sorted != np.inf]))
        if max_dist > 3.5 * min_dist:
            longest = np.argwhere(dist_arr == max_dist)
            second_longest = np.argwhere(dist_arr == max(dist_arr[dist_arr < max_dist]))
            if longest.shape != (2, 2):
                second_longest = longest[2:, :]
                longest = longest[0:2, :]
            longest_idx = np.unique(longest)
            second_longest_idx = np.unique(second_longest)
            idx_to_remove = np.intersect1d(second_longest_idx, longest_idx)[0]
            dist_arr = np.delete(dist_arr, idx_to_remove, axis=0)
            dist_arr = np.delete(dist_arr, idx_to_remove, axis=1)
            dist_arr_inf = np.where(dist_arr == 0, np.inf, dist_arr)
            mid_points = np.delete(mid_points, idx_to_remove, axis=0)
            if print_logs:
                print("Po poprawce: \n", dist_arr, "\n")
        else:
            break
    if print_logs:
        print(f"Szacunkowa długość krawędzi kafelka: {min_dist:2f} \n")
    borders = [0, 1.25, 1.75, 2.22, 2.55, img.shape[0], np.inf]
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
        if len(zero_dist[0]) < 2:
            too_small = True

    if too_small:
        dir_vect = np.array([0, 0])
        for cont in contours:
            dir_vect += (cont[1] - cont[0])
            dir_vect += (cont[2] - cont[3])
        dir_vect //= (2 * len(contours))
    else:
        dir_vect = mid_points[zero_dist[0][0]] - mid_points[zero_dist[0][1]]
    dist_arr_classified = borders_2_3_4(dist_arr_classified, dist_arr, min_dist, borders[3], borders[4], dir_vect, mid_points, tol=0.09)
    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect, mid_points, tol=0.15)
    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect, mid_points, tol=0.3)
    print("Macierz klas odległości między środkami kafelków - zaktualizowana: \n", dist_arr_classified)

    find_radius = min_dist / find_area_k
    min_ij = 0

    while len(mid_points) < 9:
        new_points = []
        it = 0
        for i in range(len(mid_points)):
            for j in range(len(mid_points)):
                if dist_arr_classified[i, j] in [1, 4] and ((i >= min_ij) or (j >= min_ij)):
                    if it == 11:
                        print("i: ", mid_points[i])
                        print("j: ", mid_points[j])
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
                        print("1: ", p1, it)
                    if new_p2:
                        new_points.append(p2)
                        print("2: ", p2, it)
                elif len(mid_points) <= 6 and dist_arr_classified[i, j] == 2 and ((i >= min_ij) or (j >= min_ij)):
                    s = ((mid_points[i] + mid_points[j]) / 2).astype(int)
                    new_s = True
                    for mid in mid_points:
                        if np.sqrt((mid[0] - s[0]) ** 2 + (mid[1] - s[1]) ** 2) < find_radius:
                            new_s = False
                    if new_s:
                        new_points.append(s)


                # for mid in mid_points:
                #     for m in range(5):
                #         for n in range(5):
                #             img[mid[1] + m, mid[0] + n] = [127, 127, 127]

                it += 1


        if len(new_points) == 0:
            if len(mid_points) < 4:
                if print_logs:
                    print("\nZnaleziono mniej niż 4 punkty")
                    print("...")

                check_nr = 0
                new_point_found = False
                while len(mid_points) < 4:
                    while not new_point_found:
                        new_point_found = False
                        if check_nr < 3:
                            diff = (improve_fact * dir_vect).astype('int')
                        elif check_nr < 6:
                            diff = (improve_fact * [-dir_vect[0], dir_vect[1]]).astype('int')
                        else:
                            raise Exception("Poszukiwanie kafelków nieudane - sprawdzono wszystkie możliwości"
                                            "i nie zaklasyfikowano żadnej jako nowy kafelek")
                        new_p1 = mid_points[check_nr % 3] - diff
                        new_p2 = mid_points[check_nr % 3] + diff

                        char_points0 = char_square_points_from_center(new_p1, min_dist)
                        char_points1 = char_square_points_from_center(new_p2, min_dist)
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

                        if tests_passed[0] > tests_passed[1]:
                            if print_logs:
                                print("Kafelek 1. wybrano jako krawędź kostki")
                            new_point = new_p1
                        elif tests_passed[0] < tests_passed[1]:
                            if print_logs:
                                print("Kafelek 2. wybrano jako krawędź kostki")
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

                        for mid in mid_points:
                            if np.sqrt((mid[0] - new_point[0])**2 + (mid[1] - new_point[1])**2) >= find_radius:
                                new_point_found = True
                        check_nr += 1

                    mid_points = np.vstack((mid_points, new_point))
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
                                                        borders[4], dir_vect, mid_points, tol=0.09)

                    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                                        mid_points, tol=0.15)

                    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect,
                                                      mid_points, tol=0.3)
                    new_point_found = False
                    if print_logs:
                        print("\nMacierz klas odległości między środkami kafelków: ")
                        print(dist_arr_classified)


            if len(mid_points) == 4:
                # Możliwe układy kafelków (x - kafelek zidentyfikowany, o - kafelek niezidentyfikowany):
                # Układ B
                # o x x     x x o     o o o     o o o
                # o x x LUB x x o LUB x x o LUB o x x
                # o o o     o o o     x x o     o x x

                if 2 not in dist_arr_classified and 3 not in dist_arr_classified and 4 not in dist_arr_classified:
                    if print_logs:
                        print("Znaleziono 4 punkty")
                        print("...")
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
                        char_points0 = char_square_points_from_center(points[0], min_dist)
                        char_points1 = char_square_points_from_center(points[1], min_dist)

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
                                                        borders[4], dir_vect, mid_points, tol=0.09)
                    dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                                        mid_points, tol=0.15)
                    dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect,
                                                      mid_points, tol=0.3)
                    if print_logs:
                        print("\nMacierz klas odległości między środkami kafelków: ")
                        print(dist_arr_classified)


            if len(mid_points) == 6:
                if print_logs:
                    print("\nZnaleziono 6 punktów - kafelki zidentyfikowane w układzie 2. ")
                    print("...")
                    print(mid_points)

                opposite_tiles = np.argwhere(dist_arr_classified == 2)
                opposite_tiles = np.unique(np.sort(opposite_tiles, axis=1), axis=0)
                neighbors = np.unique(np.argwhere(dist_arr_classified[opposite_tiles[0, 0], :] == 0))
                # print("op: ", opposite_tiles)
                # print("ngh: ", neighbors)
                first = None
                for n in neighbors:
                    if n in opposite_tiles[1]:
                        first = n

                next_to_tiles = [[opposite_tiles[0, 0], first], [opposite_tiles[0, 1],
                                                                 np.setdiff1d(opposite_tiles[1], first)[0]]]
                next_to_tiles = np.array(next_to_tiles).astype(int)
                # print("nt: ", next_to_tiles)
                mp = mid_points[next_to_tiles]
                diff = []
                for layer in mp:
                    diff.append(layer[1] - layer[0])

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
                for points in new_p1:
                    char_points = char_square_points_from_center(points, min_dist)

                    # print("cont 1: ", np.array([[m.tolist() for m in char_points[1:]]]))
                    # draw_contour(img_rgb, np.array([[m.tolist() for m in char_points[1:]]]))
                    hsv_mean, _ = colors_mean_std_minmax_in_circuit(im_HSV, char_points[1:])
                    _, rgb_std = colors_mean_std_minmax_in_circuit_rgb(img_rgb, char_points[1:])
                    if print_logs:
                        print("\nŚrednia pikseli dla HSV (dla kandydata 1): ", hsv_mean)
                        print("Odch. standardowe pikseli dla RGB (dla kandydata 1): ", rgb_std)

                    if is_color_correct([hsv_mean]):
                        tests_passed_p1 += 1
                    col_uni, std_sum = check_color_uniformity(rgb_std)
                    if col_uni:
                        tests_passed_p1 += 1
                    rgb_std_sum_1 += std_sum

                tests_passed_p2 = 0
                rgb_std_sum_2 = 0
                for points in new_p2:
                    char_points = char_square_points_from_center(points, min_dist)

                    # print("cont 2: ", np.array([[m.tolist() for m in char_points[1:]]]))
                    # draw_contour(img_rgb, np.array([[m.tolist() for m in char_points[1:]]]))
                    hsv_mean, _ = colors_mean_std_minmax_in_circuit(im_HSV, char_points[1:])
                    _, rgb_std = colors_mean_std_minmax_in_circuit_rgb(img_rgb, char_points[1:])
                    if print_logs:
                        print("\nŚrednia pikseli dla HSV (dla kandydata 2):", hsv_mean)
                        print("Odch. standardowe pikseli dla HSV (dla kandydata 2):", rgb_std)

                    if is_color_correct([hsv_mean]):
                        tests_passed_p2 += 1
                    col_uni, std_sum = check_color_uniformity(rgb_std)
                    if col_uni:
                        tests_passed_p2 += 1
                    rgb_std_sum_2 += std_sum

                if print_logs:
                    print(f"\nKandydat nr 1 - liczba testów pozytywnych: {tests_passed_p1}/6")
                    print(f"Kandydat nr 2 - liczba testów pozytywnych: {tests_passed_p2}/6")

                if tests_passed_p1 > tests_passed_p2:
                    if print_logs:
                        print("Krawędź 1. wybrano jako krawędź kostki")
                    mid_points = np.vstack((mid_points, new_p1))
                elif tests_passed_p1 < tests_passed_p2:
                    if print_logs:
                        print("Krawędź 2. wybrano jako krawędź kostki")
                    mid_points = np.vstack((mid_points, new_p2))
                else:
                    if print_logs:
                        print("Sumaryczne odch. standardowe kanałów R, G i B kandydata nr 1: ", rgb_std_sum_1)
                        print("Sumaryczne odch. standardowe kanałów R, G i B kandydata nr 2: ", rgb_std_sum_2)
                    if rgb_std_sum_1 < rgb_std_sum_2:
                        mid_points = np.vstack((mid_points, new_p1))
                        if print_logs:
                            print("Krawędź 1. wybrano jako krawędź kostki")
                    elif rgb_std_sum_1 > rgb_std_sum_2:
                        mid_points = np.vstack((mid_points, new_p2))
                        if print_logs:
                            print("Krawędź 2. wybrano jako krawędź kostki")
                    if rgb_std_sum_1 < rgb_std_sum_2:
                        raise Exception("Rekonstrukcja niejednoznaczna")

                return mid_points

        new_points = np.unique(np.array(new_points), axis=0)
        if new_points is None  or ((isinstance(new_points, List)) or (isinstance(new_points, np.ndarray)) and len(new_points) == 0):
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
                                            mid_points, tol=0.09)
        dist_arr_classified = borders_1_2(dist_arr_classified, dist_arr, min_dist, borders[2], dir_vect,
                                            mid_points, tol=0.15)
        dist_arr_classified = borders_0_1(dist_arr_classified, dist_arr, min_dist, borders[1], dir_vect, mid_points,
                                          tol=0.3)
        if print_logs:
            print("\nMacierz klas odległości między środkami kafelków - zaktualizowana:")
            print(dist_arr_classified)

    return mid_points


# FUNKCJA systemu wizyjnego (pełny pipeline: obraz z kamery -> układ kafelków kostki zapisany jako lista list/macierz)
def detect_wall(file_path_or_img, wall_deg=0, roi=None, print_logs=False):
    # ----------- Wstępne przetwarzanie obrazu -----------
    if isinstance(file_path_or_img, str):
        im = cv2.imread(file_path_or_img)
    elif isinstance(file_path_or_img, np.ndarray):
        im = file_path_or_img
    else:
        # raise TypeError("Niepoprawny typ argumentu 1.: Akceptowane typy to string lub numpy.ndarray")
        pass

    im_size = 720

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

            # Obliczamy kąt linii w stopniach
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Normalizujemy kąt do zakresu -90 do 90 stopni
            # Pion to ok. 90 lub -90 stopni, poziom to ok. 0 stopni
            if angle < 0:
                angle += 180

            # Definiujemy tolerancję (np. linie odchylone od pionu/poziomu o max 15 stopni)
            tolerance = 15
            is_horizontal = (angle < tolerance) or (angle > 180 - tolerance)
            is_vertical = (abs(angle - 90) < tolerance)

            # Zostawiamy tylko linie zbliżone do pionu lub poziomu!
            if is_horizontal or is_vertical:
                cv2.line(hough, (x1, y1), (x2, y2), 255, 2)

    dist_transform = cv2.distanceTransform(hough, cv2.DIST_L2, 5)
    _, thick_lines = cv2.threshold(dist_transform, 2.5, 255, cv2.THRESH_BINARY)

    thick_lines = thick_lines.astype(np.uint8)

    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))

    closed_h = cv2.morphologyEx(thick_lines, cv2.MORPH_CLOSE, kernel_h)
    closed_v = cv2.morphologyEx(thick_lines, cv2.MORPH_CLOSE, kernel_v)

    grid_closed = cv2.bitwise_or(closed_h, closed_v)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grid_final = cv2.dilate(grid_closed, kernel, iterations=1)

    # cv2.imshow("Obraz oryginalny - krok 1.", im)
    # cv2.imshow("Obraz szary, wyostrzony - krok 2.", sharpened_img)
    # cv2.imshow("Blackhat - krok 3.", blackhat_norm)
    # cv2.imshow("Blackhat po binaryzacji - krok 4.", thresh_bh)
    # cv2.imshow("Zamknięcie morf. po blackhat - krok 5.", closed_bh)
    # cv2.imshow("Hough 1 - krok 6.", hough)
    # cv2.imshow("Otwarcie morfologiczne - krok 7.", opened)
    # cv2.imshow("Transformata odległościowa - krok 8.", thick_lines)
    # cv2.imshow("Hough 2: - krok 9.", hough_2)

    contours, _ = cv2.findContours(grid_final, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    # # Fragment do wyrysowania wszystkich konturów
    # for c in contours:
    #     draw_contour(img_tiles_found, c, color=[80, 80, 80], thickness=2)
    #     cv2.imshow("Wszystkie kontury: ", img_tiles_found)
    #     # cv2.waitKey(1000)

    perimeter_list = []
    for i in range(len(contours)):
        perimeter = cv2.arcLength(contours[i], False)
        perimeter_list.append((i, perimeter))

    # ----------- Grupowanie konturów -----------
    repeat_num = 1
    min_diff = 5
    min_diff_start = min_diff
    group_found = False
    correct_contours_groups_combined = []
    min_group_size = 1
    max_group_size = 20
    max_repeat_num = 10
    while not group_found:
        grouped_squares = group_contour_perimeters(perimeter_list, min_diff)
        if print_logs:
            print("Lista konturów z podziałem na grupy pod względem wielkości obwodu: ")
            it = 0
            for group in grouped_squares:
                print(f"Grupa {it} - {len(group)} elementów; {group}")
                it += 1

        correct_contours_groups_combined = []
        for group in grouped_squares:
            if (min_group_size <= len(group) <= max_group_size and group[-1][1] > 0.2 * im_size) or repeat_num > max_repeat_num:
                if len(group) <= max_group_size and group[0][1] < im_size:
                    correct_contours_groups_combined.extend(group)
                group_found = True
            else:
                repeat_num += 1
                if repeat_num <= 5:
                    min_diff += 2
                elif repeat_num == 6:
                    min_diff = min_diff_start - 1
                else:
                    min_diff -= 1

    if print_logs:
        print("\nLista konturów o obwodzie zbliżonym do obwodu kafelka: \n", correct_contours_groups_combined, "\n")

    # ----------- Poszukiwanie konturów kwadratowych -----------
    repeat_num = 1
    min_correct_squares_num = 7
    max_correct_squares_num = 9
    max_repeat_num = 12
    prev_calcs = []
    square_approxes_final = []
    contour_approxes = []

    while True:
        squares_detected = []
        false_squares = []
        cont_i = 0
        for cont in correct_contours_groups_combined:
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
                else:
                    false_squares.append(cont[0])
            cont_i += 1
        # if repeat_num >= max_repeat_num and len(squares_detected) <= 5:
        #     tile_len = 0
        #     for sq in squares_detected:
        #         tile_len += tile_length_approx(sq)
        #         print("t:", tile_len)
        #     tile_len /= len(squares_detected)
        # for cont in correct_contours_groups_combined:
        #     flag = False
        #     if repeat_num == 1:
        #         contour_approx = cv2.approxPolyDP(contours[cont[0]], 0.05 * cont[1], False)
        #         if len(contour_approx) < 4 or len(contour_approx) > 7:
        #             false_squares.append(cont[0])
        #             flag = True
        #             prev_calcs.append([False, False, None])
        #         if not flag:
        #             contour_approx = extract_square(contour_approx)
        #             contour_approxes.append(contour_approx)
        #         else:
        #             contour_approxes.append(None)
        #     else:
        #         contour_approx = contour_approxes[cont_i]
        #         if contour_approx is None:
        #             flag = True
        #     if not flag:
        #         if repeat_num == 1:
        #             is_square, cond, edge_diffs = check_square_and_color(contour_approx, im_HSV, im_bgr_gauss, 0.1 * repeat_num, calculations_known=False, print_log=print_logs, draw_img=True, img_to_draw=img_tiles_found)
        #             prev_calcs.append([is_square, cond, edge_diffs])
        #         else:
        #             _, bc, pc = prev_calcs[cont_i]
        #             is_square, _, _ = check_square_and_color(contour_approx, im_HSV, im_bgr_gauss, 0.1 * repeat_num, calculations_known=True, basic_conditions=bc, prev_calcs=pc, print_log=print_logs, draw_img=True, img_to_draw=img_tiles_found)
        #         contour_approx = contour_approx.reshape(len(contour_approx), 2)
        #         if is_square:
        #             squares_detected.append(contour_approx)
        #         else:
        #             false_squares.append(cont[0])
        #     cont_i += 1
        if max_correct_squares_num >= len(squares_detected) >= min_correct_squares_num or repeat_num >= max_repeat_num:
            if print_logs:
                print("\nLiczba powtórzeń: ", repeat_num)
            square_approxes_final.extend(squares_detected)
            break
        repeat_num += 1

    if print_logs:
        print("\nWspółrzędne wierzchołków wykrytych kafelków: ")
        it = 1
        for sqa in square_approxes_final:
            draw_square(img_tiles_found, sqa)
            print(f"Wierzchołki {it}: {sqa}")
            it += 1

    # Możliwe układy kafelków (x - kafelek zidentyfikowany, o - kafelek niezidentyfikowany):
                # Układ 1.
                # x x x     x o x
                # o o o LUB x o x
                # x x x     x o x
                #
                # Układ 2.
                # x x x     x x o     o o o     o x x
                # x x x LUB x x o LUB x x x LUB o x x
                # o o o     x x o     x x x     o x x

                # if 1 not in dist_arr_classified:
                #     if print_logs:
                #         print("Znaleziono 6 punktów - kafelki zidentyfikowane w układzie 1.")
                #         print("...")
                #     next_to_tiles = np.argwhere(dist_arr_classified == 0)
                #     first_group = next_to_tiles[np.argwhere(next_to_tiles == 0)[:, 0]]
                #     if len(first_group) == 2:
                #         first_group = np.unique(first_group)
                #         first_group = np.unique(next_to_tiles[np.argwhere(next_to_tiles == max(first_group))[:, 0]])
                #     elif len(first_group) == 4:
                #         first_group = np.unique(first_group)
                #     pairs = np.argwhere(dist_arr_classified == 2)
                #     second_group = []
                #     for el in first_group:
                #         pairs_i = np.argwhere(pairs == el)
                #         pairs_i = pairs_i[pairs_i[:, 1] == 0]
                #         pairs_i = np.setdiff1d(pairs[pairs_i[:, 0]][:, 1], first_group)
                #         second_group.append(pairs_i[0])
                #     second_group = np.array(second_group).astype(int)
                #     s_list = []
                #     for m in range(3):
                #         el1 = mid_points[first_group[m]]
                #         el2 = mid_points[second_group[m]]
                #         s_list.append(half_point(el1, el2))
                #     mid_points = np.vstack((mid_points, s_list))
                #     return mid_points, min_dist
        cv2.imshow("Kafelki - wykryte kontury", img_tiles_found)

    prev_mids = []
    tile_len = 0
    for tile_nodes in square_approxes_final:
        prev_mids.append(char_square_points(tile_nodes, only_mid=True))
        tile_len += tile_length_approx(tile_nodes)

    tile_len /= len(prev_mids)

    all_mids = recover_lost_squares(prev_mids, square_approxes_final, img_tiles_mids_all, im_HSV, im_bgr_gauss, tile_len, print_logs=print_logs)
    if all_mids is None:
        # raise Exception("Nie wykryto kafelków")
        pass
    if len(all_mids) != 9:
        # raise Exception(f"Niepoprawna liczba wykrytych kafelków: {len(all_mids)}")
        pass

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

    if print_logs:
        for i in range(len(all_mids_sorted)):
            for m in range(5):
                for n in range(5):
                    img_tiles_mids_all[all_mids[i, 1] + n, all_mids[i, 0] + m] = [127, 127, 127]

    wall_colors = []
    tile_colors = []
    if print_logs:
        print("\nBarwy kafelków w przestrzeni HSV i wykryty kolor:")
    i = 0

    while i < len(HSV_mean):
        HSV = HSV_mean[i]
        H, S, V = HSV
        if S < 65 and V > 135:
            col = TileColor.WHITE
        elif (H < 1 or H > 165) and S > 100 and V > 100:
            col = TileColor.RED
        elif 1 <= H < 21 and S > 100 and V > 100:
            col = TileColor.ORANGE
        elif 21 <= H < 40 and S > 80 and V > 100:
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

                col_corr = is_color_correct(col_mean)
                if col_corr:
                    HSV_mean[i] = col_mean[0].astype(np.int16)
                    i -= 1
                else:
                    k -= 0.2
            if k <= 0:
                col = None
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

    for _ in range(5):
        pipeline.wait_for_frames()

    frames = pipeline.wait_for_frames()
    col_frame = frames.get_color_frame()
    if not col_frame or col_frame is None:
        print("Błąd frames.get_color_frame()")
        return False

    # Konwersja klatki wideo na format macierzy Numpy
    frame = np.asanyarray(col_frame.get_data())

    y_up_offset = 200
    y_down_offset = 40
    x_left_offset = 180
    x_right_offset = 180
    zoom = 2.0

    h, w, _ = frame.shape
    start_y, end_y = int(h / 2 - y_up_offset), int(h / 2 + y_down_offset)
    start_x, end_x = int(w / 2 - x_left_offset), int(w / 2 + x_right_offset)

    frame_cut = frame[start_y:end_y, start_x:end_x]
    frame_detailed = cv2.resize(frame_cut, (0, 0), fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

    temp_file_name = f"cam_images/wall_{walls_scanned}.jpg"
    cv2.imwrite(temp_file_name, frame_detailed)
    print(f"Analiza ścianki nr: {walls_scanned}")
    try:
        colors = detect_wall(frame_detailed, wall_deg=wall_deg_list[walls_scanned])
        print(f"Zeskanowano ściankę nr: {walls_scanned}\n")
        glob_tiles_list.append(colors)
        return True
    except Exception as e:
        print(f"Błąd analizy: {e}\n")
        return False


# ------------- Kod do testów dla każdej ścianki z osobna ------------
#
# img_nr = 11
# tc = detect_wall(f'photos/{img_nr}/image0.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image1.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image2.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image3.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image4.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image5.jpeg', 3, print_logs=True)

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
cv2.waitKey(0)

# print("\nKolory kafelków: ", tc)

