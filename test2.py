from database_helper import DBHelper
where_param = ""

if not where_param:
    print("Kosong")
else:
    print("OKEE")

str_join = " ".join(["Satu", "Dua", "", str(4), "Tiga"])
print(str_join)

test_list = [12342, 234, 3564]
print(test_list)
print(tuple(test_list))

# Ambil data detail pengujian
db = DBHelper()
data_prediksi = db.table("tb_detail_pengujian").findAll()
db.close()

# Ambil hasil confusion matrix
data_confmat = []
for res in data_prediksi:
    db = DBHelper()
    result_confmat = db.table("tb_confmat_results").where(
        "id_detail_pengujian", "%s" % res[0], "=").findAll()
    db.close()
    data_confmat.append(result_confmat)

for idx, result in enumerate(data_confmat, 0):
    print(idx)
    print(result)
