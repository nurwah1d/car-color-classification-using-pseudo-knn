import os
import numpy as np
from flask import Flask, render_template, request, flash, redirect, url_for
from werkzeug.utils import secure_filename
from database_helper import DBHelper
from pnn import PseudoKNN
from utils import ekstraksiCiri


UPLOAD_FOLDER = os.path.join('static', 'upload_images')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/data-master")
def data_master():
    db = DBHelper()

    filtr = request.args.get('filter')
    if not filtr:
        results = db.table("tb_ekstraksi_ciri").findAll()
    elif filtr == 'maroon':
        results = db.table("tb_ekstraksi_ciri").where(
            "label", "'%s'" % filtr, "=").findAll()
    elif filtr == 'red':
        results = db.table("tb_ekstraksi_ciri").where(
            "label", "'%s'" % filtr, "=").findAll()
    elif filtr == 'orange':
        results = db.table("tb_ekstraksi_ciri").where(
            "label", "'%s'" % filtr, "=").findAll()
    elif filtr == 'yellow':
        results = db.table("tb_ekstraksi_ciri").where(
            "label", "'%s'" % filtr, "=").findAll()

    db.close()

    return render_template("data_master.html", data_citra=results)


@app.route("/pengujian", methods=['GET', 'POST'])
def pengujian():
    if request.method == 'POST':
        # db = DBHelper()
        # resConf = db.table("tb_konfigurasi").findAll()
        # db.close()

        k_input = int(request.form['k_input'])
        print("K input : %s" % k_input)
        # ratio_input = request.form['ratio_input']
        ratio_input = 0.8

        model = PseudoKNN(k_neighbors=k_input, split_ratio=ratio_input)

        predict_result, jumlah_benar, jumlah_salah, akurasi = model.predict()

        db = DBHelper()
        predict_result = db.table("tb_pengujian").findAll()
        db.close()

        data = {
            "data_citra": predict_result,
            "data_size": len(predict_result),
            "nilai_k": k_input,
            "split_ratio": ratio_input,
            "jumlah_benar": jumlah_benar,
            "jumlah_salah": jumlah_salah,
            "akurasi": np.round(akurasi, 2)
        }
        return render_template("pengujian.html", data=data)

    split_ratio = 0.8
    nilai_K = 5

    db = DBHelper()
    results = db.table("tb_pengujian").findAll()
    db.close()

    jumlah_benar = 0
    jumlah_salah = 0
    for result in results:
        if result[-2] == result[-1]:
            jumlah_benar += 1
        else:
            jumlah_salah += 1
    akurasi = (jumlah_benar / len(results)) * 100

    resultSize = len(results)

    data = {
        "data_citra": results,
        "data_size": resultSize,
        "nilai_k": nilai_K,
        "split_ratio": split_ratio,
        "jumlah_benar": jumlah_benar,
        "jumlah_salah": jumlah_salah,
        "akurasi": np.round(akurasi, 2)
    }

    return render_template("pengujian.html", data=data)


@app.route("/detail-pengujian")
def konfigurasi():
    db = DBHelper()
    data_prediksi = db.table("tb_analisis_prediksi").findAll()
    db.close()
    return render_template("detail_pengujian.html", data_prediksi=data_prediksi)


@app.route("/process-image", methods=['GET', 'POST'])
def process_image():
    if request.method == 'POST':
        # # Check file ada atau tidak dalam request
        if 'citra' not in request.files:
            flash('File not attached in request.')
            return redirect(request.url)

        # # Citra upload
        citra_upload = request.files['citra']
        if citra_upload.filename == '':
            flash('No selected file.')
            return redirect(request.url)

        data = {}

        k_input = int(request.form["k_input"])
        data["nilai_k"] = k_input

        # Simpan dan process image
        if citra_upload and allowed_file(citra_upload.filename):
            nama_file = secure_filename(citra_upload.filename)

            # Simpan citra
            filePath = os.path.join(app.config["UPLOAD_FOLDER"], nama_file)
            print("Save file path: %s" % filePath)
            citra_upload.save(filePath)
            data["file_path"] = filePath

            # Ekstrasi ciri -> RGB dan HSV
            citra_ekstraks_ciri = ekstraksiCiri(filePath)
            data["fitur_ekstraksi"] = citra_ekstraks_ciri

            model = PseudoKNN(k_neighbors=k_input)

            results, result = model.predictOne(citra_ekstraks_ciri)
            sum_jarak = 0.0
            for i in range(len(results)):
                sum_jarak += results[i][1]
                results[i].insert(0, i+1)

            progres_value = 100 - int((result[1]/sum_jarak) * 100)
            data["results"] = results
            data["result"] = result
            data["progres_value"] = progres_value

        return render_template("result_process.html", data=data)

    return redirect('/')


if __name__ == '__main__':
    app.run(debug=True)
