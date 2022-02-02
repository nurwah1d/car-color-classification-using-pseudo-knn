import os
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from database_helper import DBHelper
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
        predict_result, akurasi, id_detail_pengujian = self._predict(
            data_latih, data_uji)

        return predict_result, float(akurasi), int(id_detail_pengujian)

    def _predict(self, data_latih, data_uji):
        # Simpan detail pengujian
        db = DBHelper()
        id_detail_pengujian = db.table("tb_detail_pengujian").insertOne(
            "(split_ratio, nilai_k)", "(%s, %s)" % (self.split_ratio, self.k_neighbors))
        db.close()

        KELAS = ['maroon', 'orange', 'red', 'yellow']

        test_results = []
        for citra_uji in data_uji:
            list_distance_result_in_class = []

            idx = 0
            for kelas in KELAS:
                list_distance_in_class = []
                for citra_latih in data_latih[idx]:
                    fitur1 = tuple(citra_uji[2:-1])
                    fitur2 = tuple(citra_latih[2:-1])
                    # Get Euclidean dist
                    result_euclid_dist = self._euclideanDist(fitur1, fitur2)

                    list_distance_in_class.append(result_euclid_dist)

                # COnvert ke numpy array -> tipe data float32
                arr_distance_data = np.array(
                    list_distance_in_class, dtype=np.float32)
                arr_distance_data = np.sort(arr_distance_data)

                # Ambil k terdekat, lalu jumlahkan
                arr_k_terdekat = arr_distance_data[:self.k_neighbors]
                sum_arr_k_terdekat = np.sum(arr_k_terdekat)

                result_citra_uji = []
                result_citra_uji.append(citra_uji[0])
                result_citra_uji.append(sum_arr_k_terdekat)
                result_citra_uji.append(citra_uji[-1])
                result_citra_uji.append(kelas)

                list_distance_result_in_class.append(result_citra_uji)

                idx += 1

            # Hasil prediksi -> cari jarak terdekat
            sort_by_dist = sorted(
                list_distance_result_in_class, key=lambda x: x[1])
            prediks_class = sort_by_dist[0]
            # print("Prediksi kelas : %s" % prediks_class[-1])

            test_results.append(prediks_class)

            # Simpan citra uji
            db = DBHelper()
            db.table("tb_pengujian").insertOne(
                "(jarak_kelas,label,prediksi,id_citra,id_detail_pengujian)",
                "(%s,'%s','%s',%s,%s)" % (prediks_class[1], prediks_class[2], prediks_class[-1], prediks_class[0], id_detail_pengujian))
            db.close()

        # Get label test dan prediksi
        label_test = []
        label_pred = []
        for result in test_results:
            label_test.append(result[-2])
            label_pred.append(result[-1])

        # Hitung: precision, recall, f1-score, support
        self.hitung_prfs(label_test, label_pred, id_detail_pengujian)
        # break

        # Hitung: akurasi pengujian
        acc_score = self.hitung_akurasi(
            label_test, label_pred, id_detail_pengujian)
        # break

        # Generate confusion matrix
        self.gen_confmat(label_test, label_pred, id_detail_pengujian)

        return test_results, acc_score, id_detail_pengujian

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

    def hitung_prfs(self, label_test, label_pred, id_detail_pengujian):
        prfs = precision_recall_fscore_support(
            y_true=label_test, y_pred=label_pred, labels=["red", "maroon", "orange", "yellow"])

        new_prfs = []
        res_red = []
        res_maroon = []
        res_orange = []
        res_yellow = []
        res_red.append("red")
        res_maroon.append("maroon")
        res_orange.append("orange")
        res_yellow.append("yellow")
        for i in range(len(prfs)):
            j = 0
            for d in prfs[i]:
                if j == 0:
                    res_red.append(np.round(d, 2))
                elif j == 1:
                    res_maroon.append(np.round(d, 2))
                elif j == 2:
                    res_orange.append(np.round(d, 2))
                elif j == 3:
                    res_yellow.append(np.round(d, 2))
                j += 1

        res_red.append(id_detail_pengujian)
        res_maroon.append(id_detail_pengujian)
        res_orange.append(id_detail_pengujian)
        res_yellow.append(id_detail_pengujian)
        new_prfs.append(res_red)
        new_prfs.append(res_maroon)
        new_prfs.append(res_orange)
        new_prfs.append(res_yellow)

        prfs = new_prfs

        # Simpan ke tabel -> tb_confmat_result
        id_confmat_results = []
        for cm in prfs:
            db = DBHelper()
            id_confmat_result = db.table("tb_confmat_results").insertOne(
                "(warna,precision,recall,f1_score,support,id_detail_pengujian)", "('%s',%s,%s,%s,%s,%s)" % tuple(
                    cm)
            )
            db.close()
            id_confmat_results.append(id_confmat_result)

            i += 1

    def hitung_akurasi(self, label_test, label_pred, id_detail_pengujian):
        acc_score = accuracy_score(y_true=label_test, y_pred=label_pred)
        acc_score = np.round(acc_score*100, 2)
        # print(acc_score)
        # Update tabel_detail_pengujian
        db = DBHelper()
        db.table("tb_detail_pengujian").update(
            "akurasi = %s" % acc_score, "id", id_detail_pengujian)
        db.close()

        return acc_score

    def gen_confmat(self, label_test, label_pred, id_detail_pengujian):
        cm = confusion_matrix(y_true=label_test, y_pred=label_pred, labels=[
            "red", "maroon", "orange", "yellow"])

        plt.figure(figsize=(6, 3))
        plt.subplots_adjust(0.125, 0.225, 1.0, 0.96, 0.2, 0.2)
        ax = plt.subplot()
        sns.heatmap(cm, annot=True, ax=ax, cmap='Purples', fmt='g')

        ax.set_xlabel('\nPredicted')
        ax.set_ylabel('Actual\n')

        ax.xaxis.set_ticklabels(
            ['Red', 'Maroon', 'Orange', 'Yellow'], fontsize=8)
        ax.yaxis.set_ticklabels(
            ['Red', 'Maroon', 'Orange', 'Yellow'], fontsize=8)
        nama_file = "figure_" + \
            str(self.split_ratio*10) + "_" + str(self.k_neighbors) + ".png"
        plt.savefig("static/upload_images/" + nama_file)
        # plt.show()

        file_path = os.path.join("static", "upload_images", nama_file)

        db = DBHelper()
        db.table("tb_detail_pengujian").update(
            "image_path = '%s'" % file_path, "id", id_detail_pengujian)
        db.close()
