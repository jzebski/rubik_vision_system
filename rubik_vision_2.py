import cv2.datasets
import numpy as np
import cv2.ximgproc
from skimage.segmentation import felzenszwalb
from skimage.color import label2rgb

from rubik_vision import (disp_all_imgs_in_window, draw_contour, draw_square, inner_contour,
                          colors_mean_std_minmax_in_circuit, check_color_uniformity, is_color_correct)

import time
from typing import List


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
    groups_mean_compared_to_edge_approx = []
    for group in groups:
        group_mean = sum(group) / len(group)
        groups_mean.append((group_mean, len(group)))
        groups_mean_compared_to_edge_approx.append((group_mean / edge_approx, len(group), area))

    print("\ngroups: ", groups)
    print("mean: ", groups_mean)
    print("mean cmp: ", groups_mean_compared_to_edge_approx)

    return groups_mean_compared_to_edge_approx


def is_shape_and_color_correct(all_contours, square_contours_with_area, edge_approx=60, ang_eps=12,
                               min_area_coef=1.6, print_logs=True):
    square_contours = [x for x, y in square_contours_with_area]
    areas = [y for x, y in square_contours_with_area]
    areas_mean = sum(areas) / len(areas)
    new_contours = []
    img = np.zeros((428, 400, 3))

    print("\nŚrednie pole: ", areas_mean)

    correct_contours = []
    for cont in all_contours:
        if any(cont is sq for sq in square_contours):
            continue
        else:
            area = cv2.contourArea(cont)
            if area < min_area_coef * areas_mean:
                if print_logs:
                    print("Odrzucono kontur - zbyt małe pole powierzchni: ", area)
                    continue
            else:
                perimeter = cv2.arcLength(cont, False)
                cont = reduce_contour_size(cont, perimeter, dist_eps=0.1, ang_eps=30)
                cont = np.array(cont)
                print("Kontur uproszczony: ", cont)

                # draw_contour(img, cont, color=(255, 255, 255))
                # cv2.imshow("Kontur", img)
                # cv2.waitKey(2000)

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
                angles_diff = np.minimum(np.abs(90 - angles), np.abs(180 - angles))
                angles_diff_std = np.std(angles_diff)

                if print_logs:
                    print("Długości krawędzi: ", edges)
                    print("Kąty: ", angles)
                    print('Pole powierzchni: ', area)
                    print("Odchylenie standardowe kątów (od 90 lub 180 stopni): ", angles_diff_std)

                if angles_diff_std > ang_eps:
                    continue



                edges_grouped = group_by_len(edges, area)



    return correct_contours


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

    if check_color_uniformity(rgb_std, r_std_max=20, g_std_max=20, b_std_max=20)[0]:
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
        print("\nMacierz dystansów (przed usunięciem duplikatóœ): \n", dist_mat)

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

    new_size = 480
    img = cv2.resize(img, (new_size, int(new_size * (img.shape[0] / img.shape[1]))))

    img_bfilt = cv2.bilateralFilter(img, 9, 75, 75)
    img_LAB = cv2.cvtColor(img_bfilt, cv2.COLOR_BGR2LAB)
    img_HSV = cv2.cvtColor(img_bfilt, cv2.COLOR_BGR2HSV)

    segments = felzenszwalb(img_LAB, scale=100, sigma=0.7, min_size=60)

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
                                                      area_eps=0.25, print_logs=print_logs)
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
        square_contours_grouped, mids, dist_arr = remove_duplicate_contours(square_contours_grouped)
        area_mean = 0
        for _, area in square_contours_grouped:
            area_mean += area
        area_mean /= len(square_contours_grouped)
        edge_len = np.sqrt(area_mean)
    else:
        area_mean = 0
        edge_len = 0
        mids = []
        dist_arr = None

    if print_logs:
        print("\nSzacowane średnie pole kafelka: ", area_mean)
        print("Szacowana długość krawędzi kafelka: ", edge_len)

    for c in new_contours:
        # draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
        # cv2.imshow("Wszystkie kontury (uproszczone)", img_square_cont)
        # cv2.waitKey(1000)
        # print(cv2.contourArea(c))
        pass

    # for c, _ in square_contours_grouped:
    #     draw_contour(img_square_cont, c, color=(255, 255, 255), thickness=2)
    #     cv2.imshow("Kwadraty", img_square_cont)
    #     cv2.waitKey(1000)

    is_shape_and_color_correct(new_contours, square_contours_grouped)


    # repeat_num = 1
    # min_correct_squares_num = 7
    # max_correct_squares_num = 9
    # max_repeat_num = 8
    # prev_calcs = []
    # square_approxes_final = []
    # contour_approxes = []
    # contours_idxs = []
    # while True:
    #     figures_detected = []
    #     false_squares = []
    #     cont_i = 0
    #     for c in new_contours:
    #         flag = False
    #         if repeat_num == 1:
    #             if not flag:
    #                 contour_approx = extract_square(contour_approx)
    #                 contour_approxes.append(contour_approx)
    #             else:
    #                 contour_approxes.append(None)
    #         else:
    #             contour_approx = contour_approxes[cont_i]
    #             if contour_approx is None:
    #                 flag = True
    #         if not flag:
    #             if repeat_num == 1:
    #                 is_square, cond, edge_diffs = check_square_and_color(contour_approx, im_HSV, im_bgr_gauss,
    #                                                                      0.1 * repeat_num, calculations_known=False,
    #                                                                      print_log=print_logs, draw_img=True,
    #                                                                      img_to_draw=img_tiles_found)
    #                 prev_calcs.append([is_square, cond, edge_diffs])
    #             else:
    #                 _, bc, pc = prev_calcs[cont_i]
    #                 is_square, _, _ = check_square_and_color(contour_approx, im_HSV, im_bgr_gauss, 0.1 * repeat_num,
    #                                                          calculations_known=True, basic_conditions=bc,
    #                                                          prev_calcs=pc, print_log=print_logs, draw_img=True,
    #                                                          img_to_draw=img_tiles_found)
    #             contour_approx = contour_approx.reshape(len(contour_approx), 2)
    #             if is_square:
    #                 figures_detected.append(contour_approx)
    #                 contours_idxs.append(cont_i)
    #             else:
    #                 false_squares.append(cont[0])
    #         cont_i += 1
    #     if max_correct_squares_num >= len(figures_detected) >= min_correct_squares_num or repeat_num >= max_repeat_num:
    #         if print_logs:
    #             print("\nLiczba powtórzeń: ", repeat_num)
    #         square_approxes_final.extend(figures_detected)
    #         break
    #     repeat_num += 1

    return img_with_contours




# time_start = time.time()
plogs = True

i1 = detect_wall_fs("cam_images/wall_11.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i2 = detect_wall_fs("cam_images/wall_12.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i3 = detect_wall_fs("cam_images/wall_13.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i4 = detect_wall_fs("cam_images/wall_14.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i5 = detect_wall_fs("cam_images/wall_15.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i6 = detect_wall_fs("cam_images/wall_16.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i7 = detect_wall_fs("cam_images/wall_17.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i8 = detect_wall_fs("cam_images/wall_18.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i9 = detect_wall_fs("cam_images/wall_19.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
# i10 = detect_wall_fs("cam_images/wall_20.jpg", 0, roi=[0.35, 0.7, 0.54, 0.8], print_logs=plogs)
#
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
# i9 = detect_wall_fs("cam_images/wall_20.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
# i10 = detect_wall_fs("cam_images/wall_30.jpg", 0, roi=[0.15, 0.7, 0.44, 0.75], print_logs=True)
