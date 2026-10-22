import cv2.datasets
import numpy as np
import cv2.ximgproc
from skimage.segmentation import felzenszwalb
from skimage.color import label2rgb
from skimage.measure import regionprops

from rubik_vision import (disp_all_imgs_in_window, draw_contour, draw_square, inner_contour, recover_lost_squares,
                          colors_mean_std_minmax_in_circuit, check_color_uniformity, is_color_correct, extract_square,
                          sort_by_y, sort_by_x, borders_0_1, borders_1_2, borders_2_3_4, half_point,
                          char_square_points_from_center, colors_mean_std_minmax_in_circuit_rgb)

import time
from typing import List

import test


def ang_three_points(p1, p2, p3, return_v_lens=False):
    p1 = np.array(p1)
    p2 = np.array(p2)
    p3 = np.array(p3)

    v21 = p1 - p2
    v23 = p3 - p2
    v21_len = np.linalg.norm(v21)
    v23_len = np.linalg.norm(v23)

    cos_ang = (v21 @ v23)/(v21_len * v23_len)
    ang = np.degrees(np.arccos(cos_ang))

    if return_v_lens:
        return ang, v21_len
    else:
        return ang



def reduce_contour_size(all_nodes, perimeter, dist_eps, ang_eps, print_logs=False):
    contour_reduced = np.array(all_nodes[:].ravel())
    contour_reduced = np.resize(contour_reduced, (len(contour_reduced) // 2, 2))
    if print_logs:
        print("\n\n\n\nKontur startowy: ", contour_reduced)
        print("\nObwód: ", perimeter)
        print("")

    start_len = len(contour_reduced)
    red_finished = False
    i_rem_p = []
    for i in range(len(contour_reduced)):
        p_1 = contour_reduced[i % len(contour_reduced)]
        p_2 = contour_reduced[(i + 1) % len(contour_reduced)]

        dist = np.linalg.norm(p_2 - p_1)

        if dist < (dist_eps * perimeter):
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
        print("\nKontur po redukcji - krótkie krawędzie: \n", contour_reduced)

    if not red_finished:
        i_rem_p = []
        if print_logs:
            print("\n")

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
            print("\nKontur po redukcji - wersja ostateczna: \n", contour_reduced)

    return contour_reduced


def group_by_len(edges, area, edge_approx=60, max_dist=20):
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
        if edge - last_edge >= max_dist or groups_nr == -1:
            groups.append([])
            groups_nr += 1
        groups[groups_nr].append(edge)
        last_edge = edge

    groups_mean = []
    for group in groups:
        group_mean = sum(group) / len(group)
        groups_mean.append((group_mean, len(group)))

    print("\ngroups: ", groups)
    print("mean: ", groups_mean)

    return groups_mean


def find_lost_contours(all_contours, square_contours_with_area, img_hsv, img_rgb, edge_approx=45, ang_eps=10,
                               edge_len_eps=0.25, min_area_coef=1.2, max_area=12500, print_logs=True):
    square_contours = [x for x, y in square_contours_with_area]
    areas = [y for x, y in square_contours_with_area]
    if len(square_contours) == 0:
        areas_mean = edge_approx ** 2
    else:
        areas_mean = sum(areas) / len(areas)
    img = np.zeros((428, 480, 3))
    img_2 = np.zeros((428, 480, 3))

    print("\nŚrednie pole: ", areas_mean)

    correct_contours = []
    edges_list = []
    angles_list = []
    for cont in all_contours:
        if any(cont is sq for sq in square_contours):
            continue
        else:

            area = cv2.contourArea(cont)
            if area < min_area_coef * areas_mean:
                if print_logs:
                    print("Odrzucono kontur - zbyt małe pole powierzchni: ", area)
                    continue
            elif area > max_area:
                if print_logs:
                    print("Odrzucono kontur - zbyt duże pole powierzchni: ", area)
                    continue
            else:
                # draw_contour(img, cont, color=(127, 127, 127))
                # cv2.imshow("Kontur przed", img)
                # cv2.waitKey(500)

                perimeter = cv2.arcLength(cont, False)
                cont = reduce_contour_size(cont, perimeter, dist_eps=0.09, ang_eps=30)
                cont = np.array(cont)
                print("Kontur uproszczony: ", cont)

                # draw_contour(img_2, cont, color=(255, 255, 255))
                # cv2.imshow("Kontur", img_2)
                # cv2.waitKey(500)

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
                angles_diff = np.minimum(np.abs(90 - angles), np.abs(180 - angles), np.abs(270 - angles))
                angles_diff_std = np.mean(angles_diff)

                if print_logs:
                    print("Długości krawędzi: ", edges)
                    print("Kąty: ", angles)
                    print('Pole powierzchni: ', area)
                    print("Odchylenie kątów (od 90 lub 180 stopni): ", angles_diff_std)

                if angles_diff_std > ang_eps:
                    continue

                edges_grouped = group_by_len(edges, area)
                correct_edge_len = True
                for edge_len, nr_edges in edges_grouped:
                    diff = abs((edge_len / edge_approx) - np.round(edge_len / edge_approx))          # odchył od wielokrotności długości krawędzi kafelka
                    if print_logs:
                        print("Średni Odchył: ", diff)
                    if diff >= edge_len_eps:
                        correct_edge_len = False

                if not correct_edge_len:
                    print("Niepoprawne długości krawędzi")
                    continue

                cont = np.array(cont[:].ravel())
                cont = np.resize(cont, (len(cont) // 2, 2))

                inn_cont = inner_contour(cont, k=0.65)
                hsv_mean, _ = colors_mean_std_minmax_in_circuit(img_hsv, inn_cont)
                _, rgb_std = colors_mean_std_minmax_in_circuit(img_rgb, inn_cont)

                if not is_color_correct([hsv_mean]):
                    print("\nNiepoprawny kolor")
                    continue

                if print_logs:
                    print("\nŚrednia pikseli dla HSV: ", hsv_mean)
                    print("Odch. standardowe pikseli dla RGB ", rgb_std)

                if check_color_uniformity(rgb_std, r_std_max=21, g_std_max=21, b_std_max=21)[0]:
                    if print_logs:
                        print("Kolor konturu jednolity")
                else:
                    if print_logs:
                        print("Kolor konturu niejednolity")
                    continue

                correct_contours.append(cont)
                edges_list.append(edges)
                angles_list.append(angles)

    # for cont in correct_contours:
    #     draw_contour(img, cont, color=(255, 255, 255))
    #     cv2.imshow("Kontur", img)
    #     cv2.waitKey(2000)

    return correct_contours, edges_list, angles_list


def is_square_and_color_correct(contour, img_hsv, img_rgb, dim_eps=0.1, area_eps=0.1, print_logs=False):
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
    rect_surrounding_surf_area_corrected = rect_surrounding_surf_area / (1 + np.sin(2 * abs(np.deg2rad(ang))))
        # poprawka uwzględniająca fakt, że kontur kwadratowy obrócony o pewien kąt ma większy prostokąt ograniczający
        # niż kontur kwadratowy tego samego rozmiaru nieobrócony

    if print_logs:
        print("\nPole wewnątrz konturu: ", int(contour_surf_area))
        print("\nPole prostokąta ograniczającego kontur: ", int(rect_surrounding_surf_area))
        print("\nPole prostokąta ograniczającego kontur (po poprawce): ", int(rect_surrounding_surf_area_corrected))

    if (abs(contour_surf_area - rect_surrounding_surf_area_corrected) >=
            area_eps * min(contour_surf_area, rect_surrounding_surf_area_corrected)):
        if print_logs:
            print("\nPole wewnątrz konturu != pole prostokąta ograniczająego")
        return False, 0

    contour = np.array(contour[:].ravel())
    contour = np.resize(contour, (len(contour) // 2, 2))

    inn_cont = inner_contour(contour, k=0.65)
    hsv_mean, _ = colors_mean_std_minmax_in_circuit(img_hsv, inn_cont)
    _, rgb_std = colors_mean_std_minmax_in_circuit(img_rgb, inn_cont)

    if not is_color_correct([hsv_mean]):
        print("\nNiepoprawny kolor")
        return False, 0

    if print_logs:
        print("\nŚrednia pikseli dla HSV: ", hsv_mean)
        print("Odch. standardowe pikseli dla RGB ", rgb_std)

    if check_color_uniformity(rgb_std, r_std_max=21, g_std_max=21, b_std_max=21)[0]:
        if print_logs:
            print("Kolor konturu jednolity")
    else:
        if print_logs:
            print("Kolor konturu niejednolity")
        return False, 0

    return True, contour_surf_area


def group_by_area(contours, contours_areas, max_dist):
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
        if area - last_area >= max_dist or groups_nr == -1:
            groups.append([])
            groups_nr += 1
        groups[groups_nr].append((contours[i], contours_areas[i]))
        last_area = area

    if len(groups) > 1:
        groups.sort(key=lambda x: len(x))
    biggest_group = groups[-1]

    return biggest_group


def remove_duplicate_contours(contours, max_dist=25, print_logs=True):
    dist_mat = np.zeros((len(contours), len(contours)))
    centers = []

    for i in range(len(contours)):
        cont, _ = contours[i]
        m = cv2.moments(cont)
        x_c = m['m10'] / m['m00']
        y_c = m['m01'] / m['m00']
        centers.append(np.array([x_c, y_c]))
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
        print("\nMacierz dystansów (przed usunięciem duplikatów): \n", dist_mat)

    mids_too_close = (dist_mat < max_dist).astype(int)
    np.fill_diagonal(mids_too_close, 0)
    mids_too_close_idx = np.argwhere(mids_too_close == 1)
    mids_too_close_idx = np.sort(mids_too_close_idx, axis=1)
    mids_too_close_idx = np.unique(mids_too_close_idx, axis=0)
    if print_logs:
        print("Macierz indeksów do usunięcia: \n", mids_too_close_idx)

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
        print("Środki kafelków: ")
        for xc, yc in centers:
            print(f"({xc}, {yc})")
        print("\nMacierz dystansów (po usunięciu duplikatów: \n", dist_mat_updated)

    return contours, centers, dist_mat_updated


def detect_wall_fs(img_or_path, wall_deg=0, roi=None, print_logs=False):
    if print_logs:
        ts = time.time()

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

    new_size = 360
    img = cv2.resize(img, (new_size, int(new_size * (img.shape[0] / img.shape[1]))))

    img_bfilt = cv2.bilateralFilter(img, 9, 75, 75)
    img_LAB = cv2.cvtColor(img_bfilt, cv2.COLOR_BGR2LAB)
    img_HSV = cv2.cvtColor(img_bfilt, cv2.COLOR_BGR2HSV)
    img_RGB = cv2.cvtColor(img_bfilt, cv2.COLOR_BGR2RGB)

    segments = felzenszwalb(img_LAB, scale=100, sigma=0.7, min_size=60)
    segmented_img = label2rgb(segments, img_bfilt, kind='avg')

    if print_logs:
        print(f"Liczba wykrytych obszarów: {np.max(segments) + 1}")

    segments = segments.astype(np.uint8)
    segments = cv2.medianBlur(segments, 9)

    h = (segments[:-1, :] != segments[1:, :])
    v = (segments[:, :-1] != segments[:, 1:])

    edges = np.bitwise_or(h[:, :-1], v[:-1, :])
    edges = edges.astype(np.uint8) * 255

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    new_contours = []
    new_contours_perimeters = []

    min_perimeter = np.min(edges.shape) // 5
    i = 0
    for c in contours:
        perimeter = cv2.arcLength(c, False)
        if perimeter >= min_perimeter:
            c_simpler = cv2.approxPolyDP(c, 0.025 * perimeter, False)
            new_contours.append(c_simpler)
            new_contours_perimeters.append(perimeter)
        i += 1

    # Animacja poszczególnych konturów
    # img_with_contours_animated = img.copy()
    # for nc in new_contours:
    #     draw_contour(img_with_contours_animated, nc)
    #     cv2.imshow("Kontury", img_with_contours_animated)
    #     cv2.waitKey(500)

    img_with_contours = img.copy()
    if print_logs:
        cv2.drawContours(img_with_contours, new_contours, -1, (255, 255, 255), 3)

    if print_logs:
        te = time.time()
        print("Czas: ", te - ts)
        print("Liczba konturów po odfiltrowaniu najkrótszych: ", len(new_contours))

    i = 0
    img_cont_before = img.copy()
    img_cont_after = img.copy()
    for c in new_contours:
        # draw_contour(img_cont_before, c, color=(255, 255, 255), thickness=2)
        # cv2.imshow("Przed redukcją", img_cont_before)

        rc = reduce_contour_size(c, new_contours_perimeters[i], 0.08, 35)

        # draw_contour(img_cont_after, rc, color=(255, 255, 255), thickness=2)
        # cv2.imshow("Po redukcji", img_cont_after)
        # cv2.waitKey(1000)
        i += 1

    square_contours = []
    square_contours_areas = []
    img_square_cont = img.copy()
    for c in new_contours:
        cond, cont_area = is_square_and_color_correct(c, img_HSV, img_bfilt, dim_eps=0.35,
                                                      area_eps=0.3, print_logs=print_logs)
        if cond:
            square_contours.append(c)
            square_contours_areas.append(cont_area)
            # draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
            # cv2.imshow("Kwadraty", img_square_cont)
            # cv2.waitKey(1000)

    square_contours_grouped = group_by_area(square_contours, square_contours_areas, 800)
    if print_logs:
        print("\nLiczba konturów po pogrupowaniu: ", len(square_contours_grouped))
        print("\nKontury po pogrupowaniu: \n", square_contours_grouped)

    # for c, _ in square_contours_grouped:
    #     draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
    #     cv2.imshow("Kwadraty", img_square_cont)
    #     cv2.waitKey(1000)

    if len(square_contours_grouped) > 0:
        square_contours_grouped, mids_1, dist_arr = remove_duplicate_contours(square_contours_grouped)
        area_mean = 0
        for _, area in square_contours_grouped:
            area_mean += area
        area_mean /= len(square_contours_grouped)
        edge_len = np.sqrt(area_mean)
    else:
        area_mean = 0
        edge_len = 45
        mids_1 = []
        dist_arr = None

    if print_logs:
        print("\nSzacowane średnie pole kafelka: ", area_mean)
        print("Szacowana długość krawędzi kafelka: ", edge_len)

    for c, _ in square_contours_grouped:
        draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
        cv2.imshow("Kwadraty", img_square_cont)
        cv2.waitKey(1)

    lost_contours, lost_contours_edges, lost_contours_angles = find_lost_contours(new_contours, square_contours_grouped,
                                                        img_HSV, img_bfilt, edge_approx=edge_len, edge_len_eps=0.45)

    if print_logs:
        print("\nKrawędzie konturu: ", lost_contours_edges)
        print("Kąty konturu: ", lost_contours_angles)

    mids_1 = [(mid.astype(int)) for mid in mids_1]
    mids_2 = mids_from_group_of_square_contours(lost_contours, lost_contours_edges, lost_contours_angles, edge_len,
                                                print_logs=True)

    mids_2 = [[mid[0], mid[1]] for mid in mids_2]
    mids_detected = mids_1 + mids_2
    if print_logs:
        draw_mids(mids_detected, img_square_cont)

    if print_logs:
        print("")
        print("Środki na podstawie konturów: ")
        for mid in mids_detected:
            print(f"[{mid[0]}, {mid[1]}]")
        print("")

    for c in lost_contours:
        draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
        cv2.imshow("Kwadraty", img_square_cont)
        cv2.waitKey(1)

    segmented_img_with_conts_mids = segmented_img.copy()
    draw_mids(mids_detected, segmented_img_with_conts_mids)
    for c in lost_contours:
        draw_contour(segmented_img_with_conts_mids, c, color=(255, 255, 255), thickness=2)
        cv2.imshow("Srodki na segmentach", segmented_img_with_conts_mids)
        cv2.waitKey(1)

    img_with_all_contours = img.copy()
    for c in new_contours:
        draw_contour(img_with_all_contours, c)
        cv2.imshow("Kontury (wszystkie)", img_with_all_contours)
        cv2.waitKey(1)

    mids_mid = np.mean(mids_detected, axis=0)
    print("mids_mid: ", mids_mid)

    regions = regionprops(segments)
    segments_cube = []
    for mid in mids_detected:
        segment = segments[mid[1], mid[0]]
        segments_cube.append(segment)
        mask = segments == segment
        mask_sum = np.sum(mask)
        print(segment, ": ", mask_sum)

    mids_segments = []
    mids_dict = {}

    for pr in regions:
        if pr.area > 1000 and pr.area < 10000:
            print("")
            print(f"Numer segment: {pr.label}")
            print(f"Powierzchnia: {pr.area} px")
            print(f"Środek: {pr.centroid}")
            print(f"Bounding box: {pr.bbox}")

            dist = np.linalg.norm((int(pr.centroid[1]), int(pr.centroid[0])) - mids_mid)
            print(f"Dystans: {dist}")

            print("jd: ", pr.label)
            if pr.label in segments_cube:
                mids_segments.append([int(pr.centroid[1]), int(pr.centroid[0])])
                mids_dict[pr.label] = [int(pr.centroid[1]), int(pr.centroid[0])]


    print("xddd: ", mids_dict)
    print("xdddd: ", mids_segments)
    print("Środki segmentów: ", mids_segments)
    draw_mids(mids_segments, segmented_img)
    cv2.imshow("Segmenty: ", segmented_img)
    cv2.waitKey(1)

    print("segments_cube: ", segments_cube)
    print("segments_mids: ", mids_segments)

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
            print("\nWyliczony offset: ", offset)
            print("Środki do przesunięcia: ", mids_to_replace)
            print("Środek docelowy: ", mid_seg)
            print("Przesunięte środki: ", new_mids)
            mids_segments.remove(mid_seg)
            new_mids = [list(mid[0].astype(int)) for mid in new_mids]
            mids_segments.extend(new_mids)
            segments_checked.append(seg)

    print("\n Nowe środki: ", mids_segments)
    print("")

    square_contours_4_nodes = []
    for contour in square_contours:
        square_contours_4_nodes.append(extract_square(contour))

    all_mids = recover_lost_squares_fs(mids_segments, square_contours_4_nodes, img_bfilt, img_HSV, img_RGB, edge_len,
                                    print_logs=True)

    if print_logs:
        img_final = img_bfilt.copy()
        draw_mids(all_mids, img_final)
        print("Wszystkie środki: ", all_mids)
        cv2.imshow("Srodki kafelkow: ", img_final)
        cv2.waitKey(1)

    cv2.waitKey(0)

    return img_with_contours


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
    move_len = int(np.round(edge / edge_len))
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
        print("\nSzacowana długość krawędzi: ", edge_len)

    contour_fragments = []
    for i in range(len(square_contours)):
        nodes = square_contours[i]
        edges = contour_edges[i]
        angles = contour_angles[i]
        contour_fragment = {j: (nodes[j], edges[j], angles[(j - 1)]) for j in range(len(nodes))}
        contour_fragments.append(contour_fragment)

    if print_logs:
        print("\nKontury: węzły, długości, kąty: ", contour_fragments)

    first_dirs = [(contour_fragments[j][1][0] - contour_fragments[j][0][0]) for j in range(len(contour_fragments))]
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
        first_dirs[i] = new_first_dir * int(np.round(contour_fragments[i][0][1] / edge_len))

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
        mids_found = find_mids_coords_based_on_grid_coords(contour_fragments[i][0][0], grid_mids, edge_approx, print_logs=True)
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
        print("\nZnalezione środki:")
        print(mids)

    return mids


def recover_lost_squares_fs(mid_points, contours, img, im_HSV, img_rgb, edge_length, find_area_k=1.75, print_logs=False, improve_fact=1.2):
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
                                        mid_points)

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
                        # elif p1[0] < img.shape[1] or p1[1] < img.shape[0]:
                        #     new_p1 = False
                        if np.sqrt((mid[0] - p2[0]) ** 2 + (mid[1] - p2[1]) ** 2) < find_radius:
                            new_p2 = False
                        # elif p2[0] < img.shape[1] or p2[1] < img.shape[0]:
                        #     new_p2 = False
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
                    if new_s:
                        new_points.append(s)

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

        # if len(mid_points) >= 7:
        #     for mid in mid_points:
        #         for m in range(5):
        #             for n in range(5):
        #                 img[mid[1] + m, mid[0] + n] = [127, 127, 127]
        #     cv2.imshow("img", img)
        #     cv2.waitKey(0)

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



# time_start = time.time()
plogs = True

# i1 = detect_wall_fs("cam_images/wall_11.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i2 = detect_wall_fs("cam_images/wall_12.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i3 = detect_wall_fs("cam_images/wall_13.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i4 = detect_wall_fs("cam_images/wall_14.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i5 = detect_wall_fs("cam_images/wall_15.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i6 = detect_wall_fs("cam_images/wall_16.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i7 = detect_wall_fs("cam_images/wall_17.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i8 = detect_wall_fs("cam_images/wall_18.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i9 = detect_wall_fs("cam_images/wall_19.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i10 = detect_wall_fs("cam_images/wall_20.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)

# i_list = [i1, i2, i3, i4, i5, i6, i7, i8, i9, i10]
# all_img  = disp_all_imgs_in_window(i_list)

# cv2.imshow("imgs", all_img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# time_end = time.time()
# print("Czas: ", time_end - time_start)


# i1 = detect_wall_fs("cam_images/wall_21.jpg", 0, roi=[0.15, 0.7, 0.44, 0.8], print_logs=True)
# i2 = detect_wall_fs("cam_images/wall_22.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i3 = detect_wall_fs("cam_images/wall_23.jpg", 0, roi=[0.15, 0.7, 0.44, 0.8], print_logs=True)
# i4 = detect_wall_fs("cam_images/wall_24.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i5 = detect_wall_fs("cam_images/wall_25.jpg", 0, roi=[0.15, 0.7, 0.44, 0.8], print_logs=True)
# i6 = detect_wall_fs("cam_images/wall_26.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i7 = detect_wall_fs("cam_images/wall_27.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i8 = detect_wall_fs("cam_images/wall_28.jpg", 0, roi=[0, 0.7, 0.44, 0.75], print_logs=True)
# i9 = detect_wall_fs("cam_images/wall_29.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i10 = detect_wall_fs("cam_images/wall_30.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)


# i1 = detect_wall_fs("cam_images/wall_31.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i2 = detect_wall_fs("cam_images/wall_32.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i3 = detect_wall_fs("cam_images/wall_33.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i4 = detect_wall_fs("cam_images/wall_34.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i5 = detect_wall_fs("cam_images/wall_35.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i6 = detect_wall_fs("cam_images/wall_36.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i7 = detect_wall_fs("cam_images/wall_37.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i8 = detect_wall_fs("cam_images/wall_38.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i9 = detect_wall_fs("cam_images/wall_39.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i10 = detect_wall_fs("cam_images/wall_40.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)
# i11 = detect_wall_fs("cam_images/wall_41.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)   # DO POPRAWY
# i12 = detect_wall_fs("cam_images/wall_42.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)   # DO POPRAWY
# i13 = detect_wall_fs("cam_images/wall_43.jpg", 0, roi=[0.1, 0.8, 0.34, 0.9], print_logs=True)


# img_nr = 2
# tc = detect_wall_fs(f'photos/{img_nr}/image0.jpeg', 3, print_logs=True)
# tc = detect_wall_fs(f'photos/{img_nr}/image1.jpeg', 3, print_logs=True)
# tc = detect_wall_fs(f'photos/{img_nr}/image2.jpeg', 3, print_logs=True)
# tc = detect_wall_fs(f'photos/{img_nr}/image3.jpeg', 3, print_logs=True)
# tc = detect_wall_fs(f'photos/{img_nr}/image4.jpeg', 3, print_logs=True)
# tc = detect_wall_fs(f'photos/{img_nr}/image5.jpeg', 3, print_logs=True)

cv2.waitKey(0)