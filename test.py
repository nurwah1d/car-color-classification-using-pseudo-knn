import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
from database_helper import DBHelper
import numpy as np


def euclideanDist(fitur1, fitur2):
    temp = 0.0
    for i in range(len(fitur1)):
        res = (fitur2[i] - fitur1[i]) ** 2
        temp = temp + res

    distance = np.sqrt(temp)
    return np.abs(distance)


db = DBHelper()
db.dropTable("tb_analisis_prediksi")

db.create("tb_analisis_prediksi", [
    "id INTEGER PRIMARY KEY AUTOINCREMENT",
    "file_path TEXT",
    "split_ratio REAL",
    "nilai_k INTEGER",
    "data_latih INTEGER",
    "data_uji INTEGER",
    "akurasi REAL"
])


list_ratio = [0.7, 0.8, 0.9]
list_k_values = [3, 5, 7]
for ratio in list_ratio:
    for k_neighbors in list_k_values:
        KELAS = ['maroon', 'orange', 'red', 'yellow']

        data_citra = []
        data_latih = []
        data_uji = []
        data_size = 0
        data_latih_size = 0
        data_uji_size = 0
        for kelas in KELAS:
            db = DBHelper()
            results = db.table("tb_ekstraksi_ciri").where(
                "label", "'%s'" % kelas, "=").findAll()
            db.close()

            data_citra += results

            resultSize = len(results)
            data_size += resultSize

            trainSize = int(resultSize * ratio)
            # SPlit data
            data_latih_size += len(results[:trainSize])
            data_latih.append(results[:trainSize])
            data_uji_size += len(results[trainSize:])
            data_uji.extend(results[trainSize:])

        # print("Ratio : %s" % ratio)
        # print("Data citra size : %s" % data_size)
        # print("Data latih size : %s" % data_latih_size)
        # print("Data uji size : %s" % len(data_uji))

        # Klasifikasi
        test_results = []
        # i = 0
        for citra_uji in data_uji:
            list_distance_result_in_class = []

            idx = 0
            for kelas in KELAS:
                # print("Kelas : %s" % kelas)

                list_distance_in_class = []
                for citra_latih in data_latih[idx]:
                    fitur1 = tuple(citra_uji[2:-1])
                    fitur2 = tuple(citra_latih[2:-1])

                    result_euclid_dist = euclideanDist(fitur1, fitur2)

                    list_distance_in_class.append(result_euclid_dist)

                # COnvert ke numpy array -> tipe data float32
                arr_distance_data = np.array(
                    list_distance_in_class, dtype=np.float32)
                arr_distance_data = np.sort(arr_distance_data)
                # print("Data dalam kelas : %s" % len(list_distance_in_class))
                # print("%s jarak terdekat : %s" %
                #       (k_neighbors, arr_distance_data[:k_neighbors]))

                # Ambil k terdekat
                arr_k_terdekat = arr_distance_data[:k_neighbors]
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

        # Check class dengan prediksi
        jumlah_benar = 0
        jumlah_salah = 0
        label_test = []
        label_pred = []
        for result in test_results:
            if result[2] == result[-1]:
                jumlah_benar += 1
            else:
                jumlah_salah += 1
            label_test.append(result[2])
            label_pred.append(result[-1])

        akurasi = np.round((jumlah_benar / len(test_results)) * 100, 2)
        # print("Jumlah prediksi benar : %s" % jumlah_benar)
        # print("Jumlah prediksi salah : %s" % jumlah_salah)
        # print("Akurasi : %s" % akurasi)

        prfs = precision_recall_fscore_support(
            y_true=label_test, y_pred=label_pred, labels=["red", "maroon", "orange", "yellow"])
        print(prfs)

        acc_score = accuracy_score(y_true=label_test, y_pred=label_pred)
        print((np.round(acc_score, 4) * 100))

        cm = confusion_matrix(y_true=label_test, y_pred=label_pred, labels=[
            "red", "maroon", "orange", "yellow"])

        # Plot confusion matrix
        plt.subplots_adjust(0.125, 0.5, 1.0, 0.95, 0.2, 0.2)
        ax = plt.subplot()
        sns.heatmap(cm, annot=True, ax=ax, cmap='Purples', fmt='g')

        ax.set_xlabel('\nPredicted')
        ax.set_ylabel('Actual\n')

        ax.xaxis.set_ticklabels(
            ['Red', 'Maroon', 'Orange', 'Yellow'], fontsize=8)
        ax.yaxis.set_ticklabels(
            ['Red', 'Maroon', 'Orange', 'Yellow'], fontsize=8)
        nama_file = "figure_" + str(ratio*10) + "_" + str(k_neighbors) + ".png"
        plt.savefig(nama_file)
        # plt.show()

        file_path = os.path.join("static", "upload_images", nama_file)
        new_entry = str(tuple([file_path, ratio, k_neighbors,
                               data_latih_size, data_uji_size, akurasi]))
        db = DBHelper()
        db.table("tb_analisis_prediksi").insertOne(
            "(file_path,split_ratio,nilai_k,data_latih,data_uji,akurasi)", new_entry)
        db.close()
        # break
    # break


db.close()

# labels, title and ticks
# ax.set_xlabel('Predicted', fontsize=20)
# ax.xaxis.set_label_position('top')
# ax.xaxis.set_ticklabels(['maroon', 'spam'], fontsize=15)
# ax.xaxis.tick_top()


# for result in test_results:
#     params = [result[0], 0.0, result[2], 'n/a']
#     params = str(tuple(params))
#     db.table("tb_pengujian").insertOne(
#         "(nama_citra, jarak_kelas, label, prediksi)", params=params)
# db.close()
