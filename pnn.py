from datetime import datetime
import numpy as np
from utils import simpanDataPengujian, splitData


class PseudoKNN:
    def __init__(self, k_neighbors=5, split_ratio=0.8):
        self.k_neighbors = k_neighbors
        self.split_ratio = split_ratio
        return

    def predict(self):
        # Split data
        data_latih, data_uji = splitData(self.split_ratio)

        # Predict
        predict_result = self._predict(data_latih, data_uji)
        # Check class dengan prediksi
        jumlah_benar = 0
        jumlah_salah = 0
        for result in predict_result:
            if result[2] == result[-1]:
                jumlah_benar += 1
            else:
                jumlah_salah += 1

        akurasi = (jumlah_benar / len(predict_result)) * 100
        print("Jumlah prediksi benar : %s" % jumlah_benar)
        print("Jumlah prediksi salah : %s" % jumlah_salah)
        print("Akurasi : %s" % akurasi)

        # Simpan hasil pengujian
        simpanDataPengujian(predict_result)

        return predict_result, jumlah_benar, jumlah_salah, akurasi

    def _predict(self, data_latih, data_uji):
        KELAS = ['maroon', 'orange', 'red', 'yellow']

        test_results = []
        for citra_uji in data_uji:
            list_distance_result_in_class = []

            idx = 0
            for kelas in KELAS:
                # print("Kelas : %s" % kelas)

                list_distance_in_class = []
                for citra_latih in data_latih[idx]:
                    fitur1 = tuple(citra_uji[2:-1])
                    fitur2 = tuple(citra_latih[2:-1])

                    result_euclid_dist = self._euclideanDist(fitur1, fitur2)

                    list_distance_in_class.append(result_euclid_dist)

                # COnvert ke numpy array -> tipe data float32
                arr_distance_data = np.array(
                    list_distance_in_class, dtype=np.float32)
                arr_distance_data = np.sort(arr_distance_data)
                # print("Data dalam kelas : %s" % len(list_distance_in_class))
                # print("%s jarak terdekat : %s" %
                #       (k_neighbors, arr_distance_data[:k_neighbors]))

                # Ambil k terdekat
                arr_k_terdekat = arr_distance_data[:self.k_neighbors]
                sum_arr_k_terdekat = np.sum(arr_k_terdekat)
                # print("Total jarak %s data terdekat : %s" %
                #       (k_neighbors, sum_arr_k_terdekat))

                result_citra_uji = []
                result_citra_uji.append(citra_uji[1])
                result_citra_uji.append(sum_arr_k_terdekat)
                result_citra_uji.append(citra_uji[-1])
                result_citra_uji.append(kelas)
                # print(result_citra_uji)

                list_distance_result_in_class.append(result_citra_uji)

                idx += 1

            # Hasil prediksi -> cari jarak terdekat
            sort_by_dist = sorted(
                list_distance_result_in_class, key=lambda x: x[1])
            prediks_class = sort_by_dist[0]
            # print("Prediksi kelas : %s" % prediks_class[-1])

            test_results.append(prediks_class)

        return test_results

    def predictOne(self, fitur_input):
        # Split data
        data_latih, data_uji = splitData(self.split_ratio)

        list_jarak_semua_kelas, predict_result = self._predictOne(
            fitur_input, data_latih)

        return list_jarak_semua_kelas, predict_result

    def _predictOne(self, fitur_input, data_latih):
        KELAS = ['maroon', 'orange', 'red', 'yellow']

        list_distance_result_in_class = []

        nama_file = "IMG_" + datetime.now().strftime("%d%m%Y_%H%M%S")

        idx = 0
        for kelas in KELAS:
            # print("Kelas : %s" % kelas)

            list_distance_in_class = []
            for citra_latih in data_latih[idx]:
                fitur1 = tuple(fitur_input)
                fitur2 = tuple(citra_latih[2:-1])

                result_euclid_dist = self._euclideanDist(fitur1, fitur2)

                list_distance_in_class.append(result_euclid_dist)

            # COnvert ke numpy array -> tipe data float32
            arr_distance_data = np.array(
                list_distance_in_class, dtype=np.float32)
            arr_distance_data = np.sort(arr_distance_data)
            # print("Data dalam kelas : %s" % len(list_distance_in_class))
            # print("%s jarak terdekat : %s" %
            #       (k_neighbors, arr_distance_data[:k_neighbors]))

            # Ambil k terdekat
            arr_k_terdekat = arr_distance_data[:self.k_neighbors]
            sum_arr_k_terdekat = np.sum(arr_k_terdekat)
            # print("Total jarak %s data terdekat : %s" %
            #       (k_neighbors, sum_arr_k_terdekat))

            result_citra_uji = []
            result_citra_uji.append(nama_file)
            result_citra_uji.append(sum_arr_k_terdekat)
            result_citra_uji.append(kelas)
            # print(result_citra_uji)

            list_distance_result_in_class.append(result_citra_uji)

            idx += 1

        # Hasil prediksi -> cari jarak terdekat
        sort_by_dist = sorted(
            list_distance_result_in_class, key=lambda x: x[1])
        prediks_class = sort_by_dist[0]
        # print("Prediksi kelas : %s" % prediks_class[-1])

        return sort_by_dist, tuple(prediks_class)

    def _euclideanDist(self, fitur1, fitur2):
        temp = 0.0
        for i in range(len(fitur1)):
            res = (fitur2[i] - fitur1[i]) ** 2

            temp = temp + res
        distance = np.sqrt(temp)
        return np.abs(distance)
