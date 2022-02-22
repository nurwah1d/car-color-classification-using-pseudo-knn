import os
import numpy as np
from flask import Flask, render_template, request, flash, redirect, Markup
from werkzeug.utils import secure_filename
from database_helper import DBHelper
from pnn import PseudoKNN
from utils import ekstraksiCiri


UPLOAD_FOLDER = os.path.join('static', 'upload_images')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

app = Flask(__name__)
app.secret_key = 'appError'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SESSION_TYPE'] = 'filesystem'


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


@app.route("/pengujian")
def pengujian():
    # Get data pengujian dengan max akurasi
    db = DBHelper()
    result_max_akurasi, id_detail_pengujian = db.table(
        "tb_detail_pengujian").select("*, MAX(akurasi) as max_akurasi").findOne()
    db.close()

    # Get data uji pada pengujian dengan max akurasi
    db = DBHelper()
    data_hasil_pengujian = db.table("tb_pengujian").select(
        "tb_ekstraksi_ciri.nama_citra, tb_pengujian.jarak_kelas, tb_pengujian.label, tb_pengujian.prediksi").join("tb_ekstraksi_ciri", "tb_ekstraksi_ciri.id", "tb_pengujian.id_citra").where("tb_pengujian.id_detail_pengujian", "%s" % id_detail_pengujian, "=").findAll()
    db.close()

    resultSize = len(data_hasil_pengujian)

    data = {
        "data_citra": data_hasil_pengujian,
        "data_size": resultSize,
        "nilai_k": result_max_akurasi[2],
        "split_ratio": result_max_akurasi[1],
        "akurasi": result_max_akurasi[3]
    }

    return render_template("pengujian.html", data=data)


@app.route("/result-pengujian", methods=["GET", "POST"])
def result_pengujian():
    if request.method == 'POST':
        k_input = int(request.form['k_input'])
        ratio_input = float(request.form['split_ratio_input'])
        # return "%s, %s" % (k_input, ratio_input)

        model = PseudoKNN(k_neighbors=k_input, split_ratio=ratio_input)

        predict_result, akurasi, id_detail_pengujian = model.predict()
        # return "OKE"

        db = DBHelper()
        result_pengujian, id_detail = db.table("tb_detail_pengujian").where(
            "id", "%s" % id_detail_pengujian, "=").findOne()
        db.close()
        print(result_pengujian)

        db = DBHelper()
        result_confmat = db.table("tb_confmat_results").where(
            "id_detail_pengujian", "%s" % id_detail_pengujian, "=").findAll()
        db.close()
        print(result_confmat)

        data = {
            "data_size": len(predict_result),
            "result_pengujian": result_pengujian,
            "result_confmat": result_confmat
        }
        return render_template("result_pengujian.html", data=data)

    return redirect(request.url)


@app.route("/detail-pengujian")
def detail_pengujian():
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

    return render_template("detail_pengujian.html", data_prediksi=data_prediksi, data_confmat=data_confmat)


@app.route("/process-image", methods=['GET', 'POST'])
def process_image():
    if request.method == 'POST':
        # Check file ada atau tidak dalam request
        if 'citra' not in request.files:
            flash(
                Markup('<strong>Sorry!</strong> File not attached in request.'), 'appError')
            # flash('File not attached in request.')
            return redirect(request.url)

        # Citra upload
        citra_upload = request.files['citra']
        if citra_upload.filename == '':
            flash(Markup('<strong>File error!</strong> No selected file.'), 'appError')
            return redirect(request.url)

        data = {}

        db = DBHelper()
        result, idx = db.table("tb_detail_pengujian").select(
            "*, MAX(akurasi) as max_akurasi").findOne()
        db.close()
        print(result)

        split_ratio = result[1]
        data["split_ratio"] = split_ratio
        k_input = result[2]
        # k_input = int(request.form["k_input"])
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
            print("Ciri citra :", citra_ekstraks_ciri)
            data["fitur_ekstraksi"] = citra_ekstraks_ciri

            model = PseudoKNN(k_neighbors=k_input, split_ratio=split_ratio)

            results, result = model.predictOne(citra_ekstraks_ciri)
            sum_jarak = 0.0
            for i in range(len(results)):
                sum_jarak += results[i][1]
                results[i].insert(0, i+1)

            progres_value = 100 - int((result[1]/sum_jarak) * 100)
            data["results"] = results
            data["result"] = result
            data["progres_value"] = progres_value
        else:
            flash(
                Markup('<strong>File error!</strong> File is not an image.'), 'appError')
            return redirect(request.url)

        # Route to result process
        return render_template("result_process.html", data=data)
    return redirect('/')


if __name__ == '__main__':
    app.run(debug=True)
