import cv2
import numpy as np
from tile_color import TileColor
from scipy.signal import find_peaks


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
def check_square_and_color(vertices, img_hsv, eps=0.05, calculations_known=False, basic_conditions=True, prev_calcs=None, print_log=False, draw_img=False, img_to_draw=None):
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
        longer_shorter_edge_diff = (max(edges_list) > 2.5 * min(edges_list))
        if edge_too_short or edge_too_long or longer_shorter_edge_diff:
            return False, False, None

        if print_log:
            print(f"Średnia długość krawędzi kostki: {round(edge_mean, 2)}")

        char_points = char_square_points(vertices)
        char_points = [[tuple(point) for point in char_points]]
        colors = colors_mean(img_hsv, char_points, 5)
        if not is_color_correct(colors):
            return False, False, None

        for el in edge_length_diff_list[1:]:
            if el >= eps * first_edge_l:
                return False, True, edge_length_diff_list

        if print_log:
            print("Warunki spełnione\n")
        return True, True, edge_length_diff_list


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
def colors_mean(img, tiles_points, k_size):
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


def is_color_correct(hsv):
    h = hsv[0][0]
    s = hsv[0][1]
    v = hsv[0][2]
    return (
            (s < 60 and v > 135) or
            ((h < 8 or h > 165) and s > 100 and v > 100) or
            (8 <= h < 25 and s > 100 and v > 100) or
            (25 <= h < 40 and s > 80 and v > 100) or
            (40 <= h < 85 and s > 80 and v > 80) or
            (90 <= h < 130 and s > 100 and v > 80)
    )


def draw_square(img, vertices, color=None, thickness=1):
    if color is None:
        color = [0, 0, 0]
    for sq_num in range(4):
        cv2.line(img, vertices[sq_num % 4], vertices[(sq_num+1) % 4], color, thickness)


def draw_contour(img, vertices, color=None, thickness=1):
    if color is None:
        color = [0, 0, 0]
    for sq_num in range(len(vertices)):
        cv2.line(img, vertices[sq_num % len(vertices)][0], vertices[(sq_num+1) % len(vertices)][0], color, thickness)



def borders_2_3(dist_arr_classified, dist_arr, min_dist, b3, base_vect, midpoints, tol, min_idx=0):
    new_dist_arr_classified = dist_arr_classified.copy()
    rows, cols = np.indices(new_dist_arr_classified.shape)
    mask_idx = (rows >= min_idx) & (cols >= min_idx)
    mask_23 = (new_dist_arr_classified == 2) | (new_dist_arr_classified == 3)
    mask_dist = (dist_arr > (b3 - 0.15) * min_dist) & (dist_arr < (b3 + 0.15) * min_dist)
    mask_all = mask_23 & mask_dist & mask_idx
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
    new_dist_arr_classified[mask_all & ~mask_res] = 3
    return new_dist_arr_classified


def recover_lost_squares(mid_points, img, im_HSV, edge_length, find_area_k=2.25, print_logs=False):
    if len(mid_points) <= 3:
        raise Exception(f"Zbyt mało wykrytych kafelków do rekonstrukcji: {len(mid_points)}")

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
            min_dist *= 1.2     # korekta wynikajaca z faktu, że aproksymacja długością krawędzi konturu jest zaniżona
                                # (gdyż wskutek operacji upraszczania konturóœ, te mają rozmiar zawsze mniejszy od
                                # rozmiaru kafelka)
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
    dir_vect = mid_points[zero_dist[0][0]] - mid_points[zero_dist[0][1]]
    dist_arr_classified = borders_2_3(dist_arr_classified, dist_arr, min_dist, borders[3], dir_vect, mid_points, tol=0.09)

    find_radius = min_dist / find_area_k
    min_ij = 0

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
                    # print(p1, p2)
                    # for m in range(5):
                    #     for n in range(5):
                    #         img[mid_points[i,1]+n, mid_points[i,0]+m] = [127, 127, 127]
                    #         img[mid_points[j,1]+n, mid_points[j,0]+m] = [127, 127, 127]
                    #         img[p1[1]+n, p1[0]+m] = [0, 0, 0]
                    #         img[p2[1]+n, p2[0]+m] = [0, 0, 0]
                    #         img[int(s[1])+n, int(s[0])+m] = [255, 255, 255]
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

        if len(new_points) == 0:
            if len(mid_points) == 4:
                # Możliwe układy kafelków (x - kafelek zidentyfikowany, o - kafelek niezidentyfikowany):
                # Układ B
                # o x x     x x o     o o o     o o o
                # o x x LUB x x o LUB x x o LUB o x x
                # o o o     o o o     x x o     o x x

                if 2 not in dist_arr_classified and 3 not in dist_arr_classified and 4 not in dist_arr_classified:
                    if print_logs:
                        print("Znaleziono 4 punkty - kafelki zidentyfikowane w układzie B ")
                        print("...")
                        mid_points = np.array(mid_points[sort_by_y(np.array(mid_points))])
                        mid_points_sorted = []
                        for i in range(0, 4, 2):
                            mids_in_row = mid_points[i:(i + 2)]
                            mids_in_row = np.array(mids_in_row[sort_by_x(np.array(mids_in_row))])
                            mid_points_sorted.append(mids_in_row)

                        mid_points_sorted = np.array(mid_points_sorted)
                        diff_1 = mid_points_sorted[0, 1] - mid_points_sorted[0, 0]
                        diff_2 = mid_points_sorted[1, 1] - mid_points_sorted[0, 1]
                        diff_3 = mid_points_sorted[1, 1] - mid_points_sorted[1, 0]
                        diff_4 = mid_points_sorted[1, 0] - mid_points_sorted[0, 0]

                        new_p = [[None, None] for _ in range(4)]
                        new_p[0][0] = mid_points_sorted[0, 0] - diff_1
                        new_p[0][1] = mid_points_sorted[1, 0] - diff_3
                        new_p[1][0] = mid_points_sorted[0, 0] - diff_4
                        new_p[1][1] = mid_points_sorted[0, 1] - diff_2
                        new_p[2][0] = mid_points_sorted[0, 1] + diff_1
                        new_p[2][1] = mid_points_sorted[1, 1] + diff_3
                        new_p[3][0] = mid_points_sorted[1, 0] + diff_4
                        new_p[3][1] = mid_points_sorted[1, 1] + diff_2

                        points_correct = []
                        for points in new_p:
                            char_points0 = char_square_points_from_center(points[0], min_dist)
                            char_points1 = char_square_points_from_center(points[1], min_dist)
                            char_points0 = [[tuple(pt) for pt in char_points0]]
                            char_points1 = [[tuple(pt) for pt in char_points1]]
                            hsv_mean0 = colors_mean(im_HSV, char_points0, 1)
                            hsv_mean1 = colors_mean(im_HSV, char_points1, 1)
                            if is_color_correct(hsv_mean0) and is_color_correct(hsv_mean1):
                                points_correct.append(points)
                        if print_logs:
                            print("Znalezione punkty (układ B): ", points_correct)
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
                        dist_arr_classified = borders_2_3(dist_arr_classified, dist_arr, min_dist, borders[3], dir_vect,
                                                mid_points, tol=0.09)
                        if print_logs:
                            print("\nMacierz klas odległości między środkami kafelków: ")
                            print(dist_arr_classified)

            if len(mid_points) == 6:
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
                if print_logs:
                    print("Znaleziono 6 punktów - kafelki zidentyfikowane w układzie 2. ")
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
                    print("Kandydat na krawędź nr 1: \n", new_p1)
                new_p2 = np.array([new2_p1, new2_p2, new2_p3])
                if print_logs:
                    print("\nKandydat na krawędź nr 2: \n", new_p2)

                pix_line1, xcoords1, ycoords1 = get_line_pixels(im_HSV, new1_p1, new1_p3)
                # print("x: ", xcoords1)
                # print("y: ", ycoords1)
                v_chan_pix_line1 = pix_line1[:, 2]
                # xy_coords = np.vstack((xcoords1, ycoords1)).T
                valleys, _ = find_peaks(-v_chan_pix_line1, prominence=15, distance=10)
                if print_logs:
                    print("\nMinima lokalne krawędzi nr 1: ", valleys)

                # print("v: ", v_chan_pix_line1.shape)
                # for x, y in xy_coords:
                #     img_3[y, x] = [127, 127, 127]

                # print("val: ", valleys)
                # print("v1: ", v_chan_pix_line1[valleys[0]])
                # print("v2: ", v_chan_pix_line1[valleys[1]])
                # p1x, p1y = xy_coords[valleys[1]]
                # img_3[p1y, p1x] = [255, 255, 255]
                # img_3[p1y+1, p1x+1] = [255, 255, 255]
                # img_3[p1y+2, p1x+2] = [255, 255, 255]
                # img_3[p1y+3, p1x+3] = [255, 255, 255]
                # img_3[p1y+4, p1x+4] = [255, 255, 255]
                # img_3[p1y, p1x] = [127, 127, 127]
                # print()

                pix_line2, xcoords2, ycoords2 = get_line_pixels(im_HSV, new2_p1, new2_p3)
                # print("x: ", xcoords2)
                # print("y: ", ycoords2)
                v_chan_pix_line2 = pix_line2[:, 2]
                # print(v_chan_pix_line2)
                # xy_coords2 = np.vstack((xcoords2, ycoords2)).T
                valleys2, _ = find_peaks(-v_chan_pix_line2, prominence=15, distance=10)
                if print_logs:
                    print("\nMinima lokalne krawędzi nr 2: ", valleys2)

                def correct_local_mins_location(valley, line_len):
                    whole_tile = abs(valley[1] - valley[0])
                    return (whole_tile > min(valley) and whole_tile > (line_len - max(valley))
                            and 0.5 < (line_len - max(valley))/min(valley) < 2)

                if valleys.shape != (2,) and valleys2.shape == (2,):
                    if correct_local_mins_location(valleys2, len(v_chan_pix_line2)):
                        if print_logs:
                            print("Krawędź 2 jest krawędzią kostki")
                        mid_points = np.vstack((mid_points, new_p2))
                elif valleys2.shape != (2,) and valleys.shape == (2,):
                    if correct_local_mins_location(valleys, len(v_chan_pix_line1)):
                        if print_logs:
                            print("Krawędź 1 jest krawędzią kostki")
                        mid_points = np.vstack((mid_points, new_p1))
                elif valleys2.shape != (2,) and valleys.shape != (2,):
                    if print_logs:
                        print("Błąd - Ekstrapolacja środków kafelków nieudana (obie opcje wykluczone)")
                else:
                    if print_logs:
                        print("Błąd - Ekstrapolacja środków kafelków nieudana (żadna opcja niewykluczona)")

                return mid_points, min_dist

                # print("v: ", v_chan_pix_line2.shape)
                # for x, y in xy_coords2:
                #     img_3[y, x] = [127, 127, 127]

                # print("val: ", valleys2)
                # print("v1: ", v_chan_pix_line2[valleys2[0]])
                # p1x, p1y = xy_coords2[valleys2[0]]
                # img_3[p1y, p1x] = [255, 255, 255]
                # img_3[p1y+1, p1x+1] = [255, 255, 255]
                # img_3[p1y+2, p1x+2] = [255, 255, 255]
                # img_3[p1y+3, p1x+3] = [255, 255, 255]
                # img_3[p1y+4, p1x+4] = [255, 255, 255]
                # img_3[p1y, p1x] = [127, 127, 127]

                # elif len(first_group) == 4:
                #     first_group = np.unique(first_group)
                # pairs = np.argwhere(dist_arr_classified == 2)
                # second_group = []
                # for el in first_group:
                #     pairs_i = np.argwhere(pairs == el)
                #     pairs_i = pairs_i[pairs_i[:, 1] == 0]
                #     pairs_i = np.setdiff1d(pairs[pairs_i[:, 0]][:, 1], first_group)
                #     second_group.append(pairs_i[0])
                # second_group = np.array(second_group).astype(int)
                # s_list = []
                # for m in range(3):
                #     el1 = mid_points[first_group[m]]
                #     el2 = mid_points[second_group[m]]
                #     s_list.append(half_point(el1, el2))
                # mid_points = np.vstack((mid_points, s_list))
                # print("")
                # return []

        new_points = np.unique(np.array(new_points), axis=0)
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
        dist_arr_classified = borders_2_3(dist_arr_classified, dist_arr, min_dist, borders[3], dir_vect, mid_points,
                                          tol=0.09)
        if print_logs:
            print("\nMacierz klas odległości między środkami kafelków - zaktualizowana:")
            print(dist_arr_classified)

    return mid_points


def detect_wall(file_path_or_img, wall_deg=0, print_logs=False):
    # ----------- Wstępne przetwarzanie obrazu -----------
    if isinstance(file_path_or_img, str):
        im = cv2.imread(file_path_or_img)
    elif isinstance(file_path_or_img, np.ndarray):
        im = file_path_or_img

    im_size = 720

    im = cv2.resize(im, [im_size, int(im_size * (im.shape[0]/im.shape[1]))])
    img_tiles_found = im.copy()
    img_tiles_mids_all = im.copy()
    img_colors_detected = im.copy()

    gray_img = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    gray_img = cv2.GaussianBlur(gray_img, (3, 3), 0)

    im_HSV = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)

    edges = cv2.Canny(gray_img, 20, 65)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    # Fragment do wyrysowania wszystkich konturów

    for c in contours:
        draw_contour(img_tiles_found, c, color=[80, 80, 80], thickness=2)
        cv2.imshow("Wszystkie kontury: ", img_tiles_found)
        cv2.waitKey(500)

    cv2.waitKey(10000)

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
    min_group_size = 6
    max_group_size = 12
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
                    is_square, cond, edge_diffs = check_square_and_color(contour_approx, im_HSV, 0.1 * repeat_num, calculations_known=False, print_log=print_logs, draw_img=False, img_to_draw=img_tiles_found)
                    prev_calcs.append([is_square, cond, edge_diffs])
                else:
                    _, bc, pc = prev_calcs[cont_i]
                    is_square, _, _ = check_square_and_color(contour_approx, im_HSV, 0.1 * repeat_num, calculations_known=True, basic_conditions=bc, prev_calcs=pc, print_log=print_logs, draw_img=False, img_to_draw=img_tiles_found)
                contour_approx = contour_approx.reshape(len(contour_approx), 2)
                if is_square:
                    squares_detected.append(contour_approx)
                else:
                    false_squares.append(cont[0])
            cont_i += 1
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

        cv2.imshow("Kafelki - wykryte kontury", img_tiles_found)

    prev_mids = []
    tile_len = 0
    for tile_nodes in square_approxes_final:
        prev_mids.append(char_square_points(tile_nodes, only_mid=True))
        tile_len += tile_length_approx(tile_nodes)

    tile_len /= len(prev_mids)

    all_mids = recover_lost_squares(prev_mids, img_tiles_mids_all, im_HSV, tile_len, print_logs=print_logs)
    if all_mids is None:
        raise Exception("Nie wykryto kafelków")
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

    HSV_mean = colors_mean(im_HSV, char_points, 5)

    if print_logs:
        for i in range(len(all_mids_sorted)):
            for m in range(5):
                for n in range(5):
                    img_tiles_mids_all[all_mids[i, 1] + n, all_mids[i, 0] + m] = [127, 127, 127]

    wall_colors = []
    tile_colors = []
    for i in range(len(HSV_mean)):
        HSV = HSV_mean[i]
        H, S, V = HSV
        if S < 60 and V > 135:
            col = TileColor.WHITE
        elif (H < 8 or H > 165) and S > 100 and V > 100:
            col = TileColor.RED
        elif 8 <= H < 25 and S > 100 and V > 100:
            col = TileColor.ORANGE
        elif 25 <= H < 40 and S > 80 and V > 100:
            col = TileColor.YELLOW
        elif 40 <= H < 85 and S > 80 and V > 80:
            col = TileColor.GREEN
        elif 90 <= H < 130 and S > 100 and V > 80:
            col = TileColor.BLUE
        else:
            if print_logs:
                print("Niepoprawnie zidentyfikowany kolor")
            raise Exception("Kolor nie mieści się w progach")
        tile_colors.append(col)
        if i == 4:
            wall_colors.append(col)

    if print_logs:
        print("\nBarwy kafelków w przestrzeni HSV i wykryty kolor:")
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


# ------------- Kod do testów dla każdej ścianki z osobna ------------
#
# img_nr = 11
# tc = detect_wall(f'photos/{img_nr}/image0.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image1.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image2.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image3.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image4.jpeg', 3, print_logs=True)
# tc = detect_wall(f'photos/{img_nr}/image5.jpeg', 3, print_logs=True)

tc = detect_wall("cam_images/wall_11.jpg", 0, print_logs=True)

# print("\nKolory kafelków: ", tc)

cv2.waitKey(0)
cv2.destroyAllWindows()
