import cv2
import numpy as np
from utils import ekstraksiCiri, splitData
from pnn import PseudoKNN


def euclideanDist(fitur1, fitur2):
    temp = 0.0
    for i in range(len(fitur1)):
        res = (fitur2[i] - fitur1[i]) ** 2

        temp = temp + res
    distance = np.sqrt(temp)
    return np.abs(distance)


split_ratio = 0.8
nilai_k = 5

filePath = "upload_images/04883.jpg"

fitur_ekstraksi = ekstraksiCiri(filePath)
print("Fitur ekstraksi : %s" % fitur_ekstraksi)

data_latih, data_uji = splitData(split_ratio)

KELAS = ['maroon', 'orange', 'red', 'yellow']

nama_file = "TEST_IMAGE"


test_list = [fitur_ekstraksi]
test_results = []
for fitur_citra in test_list:
    list_distance_result_in_class = []

    idx = 0
    for kelas in KELAS:
        list_distance_in_class = []
        for citra_latih in data_latih[idx]:
            fitur1 = tuple(fitur_citra)
            fitur2 = tuple(citra_latih[2:-1])
            # print(fitur1, fitur2)

            result_euclid_dist = euclideanDist(fitur1, fitur2)
            # print(result_euclid_dist)

            list_distance_in_class.append(result_euclid_dist)
        # COnvert ke numpy array -> tipe data float32
        arr_distance_data = np.array(
            list_distance_in_class, dtype=np.float32)
        print(arr_distance_data[:7])
        arr_distance_data = np.sort(arr_distance_data)
        # print(arr_distance_data[:nilai_k])

        # Ambil k terdekat
        arr_k_terdekat = arr_distance_data[:nilai_k]
        print(arr_k_terdekat)
        sum_arr_k_terdekat = np.sum(arr_k_terdekat)
        print(sum_arr_k_terdekat)

        result_citra_uji = []
        result_citra_uji.append(nama_file)
        result_citra_uji.append(sum_arr_k_terdekat)
        result_citra_uji.append(kelas)
        print(result_citra_uji)

        list_distance_result_in_class.append(result_citra_uji)
        idx += 1

    # Hasil prediksi -> cari jarak terdekat
    sort_by_dist = sorted(
        list_distance_result_in_class, key=lambda x: x[1])
    prediks_class = sort_by_dist[0]
    # print("Prediksi kelas : %s" % prediks_class[-1])

    test_results.append(prediks_class)


print(test_results)
