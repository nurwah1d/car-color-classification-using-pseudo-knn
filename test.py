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


db.dropTable("tb_pengujian")

db.dropTable("tb_detail_pengujian")
db.create("tb_detail_pengujian", [
    "id INTEGER PRIMARY KEY AUTOINCREMENT",
    "split_ratio REAL",
    "nilai_k INTEGER",
    "akurasi REAL",
    "image_path TEXT"
])

db.create("tb_pengujian", [
    "id INTEGER PRIMARY KEY AUTOINCREMENT",
    "jarak_kelas REAL",
    "label TEXT",
    "prediksi TEXT",
    "id_citra",
    "id_detail_pengujian"
])

db.dropTable("tb_confmat_results")
db.create("tb_confmat_results", [
    "id INTEGER PRIMARY KEY AUTOINCREMENT",
    "warna TEXT",
    "precision REAL",
    "recall REAL",
    "f1_score REAL",
    "support INTEGER",
    "id_detail_pengujian INTEGER",
])

db.close()


list_ratio = [0.7, 0.8, 0.9]
list_k_values = [3, 5, 7]
for ratio in list_ratio:
    for k_neighbors in list_k_values:
        # Simpan detail pengujian
        db = DBHelper()
        id_detail_pengujian = db.table("tb_detail_pengujian").insertOne(
            "(split_ratio, nilai_k)", "(%s, %s)" % (ratio, k_neighbors))
        db.close()
        print("Id detail pengujian: %s" % id_detail_pengujian)

        KELAS = ['maroon', 'orange', 'red', 'yellow']
        id_confmat_colors = []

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

        print("Ratio : %s" % ratio)
        print("Nilai k : %s" % k_neighbors)
        print("Data citra size : %s" % data_size)
        print("Data latih size : %s" % data_latih_size)
        print("Data uji size : %s" % len(data_uji))

        # Klasifikasi
        test_results = []
        # i = 0
        for citra_uji in data_uji:
            list_distance_result_in_class = []

            idx = 0
            for kelas in KELAS:
                list_distance_in_class = []
                for citra_latih in data_latih[idx]:
                    fitur1 = tuple(citra_uji[2:-1])
                    fitur2 = tuple(citra_latih[2:-1])

                    result_euclid_dist = euclideanDist(fitur1, fitur2)

                    list_distance_in_class.append(result_euclid_dist)

                # Convert ke numpy array -> tipe data float32
                arr_distance_data = np.array(
                    list_distance_in_class, dtype=np.float32)
                arr_distance_data = np.sort(arr_distance_data)
                # print("Data dalam kelas : %s" % len(list_distance_in_class))
                # print("%s jarak terdekat : %s" %
                #       (k_neighbors, arr_distance_data[:k_neighbors]))

                # Ambil k terdekat
                arr_k_terdekat = arr_distance_data[:k_neighbors]
                # Jumlahkan k jarak terdekat
                sum_arr_k_terdekat = np.sum(arr_k_terdekat)
                # print("Total jarak %s data terdekat : %s" %
                #       (k_neighbors, sum_arr_k_terdekat))

                result_citra_uji = []
                result_citra_uji.append(citra_uji[0])
                result_citra_uji.append(sum_arr_k_terdekat)
                result_citra_uji.append(citra_uji[-1])
                result_citra_uji.append(kelas)
                # print(result_citra_uji)

                list_distance_result_in_class.append(result_citra_uji)

                idx += 1
                # break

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

        # Check class dengan prediksi
        jumlah_benar = 0
        jumlah_salah = 0
        label_test = []
        label_pred = []
        for result in test_results:
            # print(result[-2], result[-1])
            # print(result)
            # break
            if result[-2] == result[-1]:
                jumlah_benar += 1
            else:
                jumlah_salah += 1
            label_test.append(result[-2])
            label_pred.append(result[-1])

        # break
        # akurasi = np.round((jumlah_benar / len(test_results)) * 100, 2)
        # print("Jumlah prediksi benar : %s" % jumlah_benar)
        # print("Jumlah prediksi salah : %s" % jumlah_salah)

        prfs = precision_recall_fscore_support(
            y_true=label_test, y_pred=label_pred, labels=["red", "maroon", "orange", "yellow"])
        KELAS = ["red", "maroon", "orange", "yellow"]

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

        # print(prfs[0])
        # print(prfs[1])
        # print(prfs[2])
        # print(prfs[3])
        # break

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
        # break

        acc_score = accuracy_score(y_true=label_test, y_pred=label_pred)
        acc_score = np.round(acc_score*100, 2)
        print(acc_score)
        # Update tabel_detail_pengujian
        db = DBHelper()
        db.table("tb_detail_pengujian").update(
            "akurasi = %s" % acc_score, "id", id_detail_pengujian)
        db.close()
        # break

        cm = confusion_matrix(y_true=label_test, y_pred=label_pred, labels=[
            "red", "maroon", "orange", "yellow"])

        # Plot confusion matrix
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
        nama_file = "figure_" + str(ratio*10) + "_" + str(k_neighbors) + ".png"
        plt.savefig("static/upload_images/" + nama_file)
        # plt.show()

        file_path = os.path.join("static", "upload_images", nama_file)

        db = DBHelper()
        db.table("tb_detail_pengujian").update(
            "image_path = '%s'" % file_path, "id", id_detail_pengujian)
        db.close()
        # break
    # break
