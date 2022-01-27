import cv2 as cv
import numpy as np
from database_helper import DBHelper


def simpanDataPengujian(predict_result):
    db = DBHelper()
    db.dropTable("tb_pengujian")

    db.create("tb_pengujian", [
        "id INTEGER PRIMARY KEY AUTOINCREMENT",
        "nama_citra TEXT",
        "jarak_kelas REAL",
        "label TEXT",
        "prediksi TEXT"
    ])

    for result in predict_result:
        params = str(tuple(result))
        db.table("tb_pengujian").insertOne(
            "(nama_citra, jarak_kelas, label, prediksi)", params=params)
    db.close()


def splitData(split_ratio):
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

        trainSize = int(resultSize * split_ratio)
        # SPlit data
        data_latih_size += len(results[:trainSize])
        data_latih.append(results[:trainSize])

        data_uji_size += len(results[trainSize:])
        data_uji.extend(results[trainSize:])

    print("Ratio : %s" % split_ratio)
    print("Data citra size : %s" % data_size)
    print("Data latih size : %s" % data_latih_size)
    print("Data uji size : %s" % len(data_uji))

    return data_latih, data_uji


def ekstraksiCiri(filePath):
    image = cv.imread(filePath)

    # Resize image to 600x400
    image = resizeCitra(image)

    # Get ROI
    H, W, CH = image.shape
    roi_start = 0.35
    roi_start_hz = 0.3
    roi_end = 0.7
    roi = image[int(H*roi_start):int(H*roi_end),
                int(W*roi_start_hz):int(W*roi_end), :]

    # Simpan
    file_name = "images_roi" + ".jpg"
    cv.imwrite(file_name, roi)

    # Convert to RGB
    image = cvtToRGB(roi)

    # Get layer R-G-B
    imageRed = image[:, :, 2]
    meanRed = np.mean(imageRed, dtype=np.float32)
    imageGreen = image[:, :, 1]
    meanGreen = np.mean(imageGreen, dtype=np.float32)
    imageBlue = image[:, :, 0]
    meanBlue = np.mean(imageBlue, dtype=np.float32)
    # print(meanRed, meanGreen, meanBlue)

    # Convert to HSV
    image_hsv = cvtToHSV(roi)

    # Get layer H-S-V
    imageHue = image_hsv[:, :, 0]
    meanHue = np.mean(imageHue, dtype=np.float32)
    imageSaturation = image_hsv[:, :, 1]
    meanSaturation = np.mean(imageSaturation, dtype=np.float32)
    imageValue = image_hsv[:, :, 2]
    meanValue = np.mean(imageValue, dtype=np.float32)
    # print(meanHue, meanSaturation, meanValue)

    return [meanRed, meanGreen, meanBlue, meanHue, meanSaturation, meanValue]


def cvtToRGB(image):
    return cv.cvtColor(image, cv.COLOR_BGR2RGB)


def cvtToHSV(image):
    return cv.cvtColor(image, cv.COLOR_RGB2HSV)


def resizeCitra(image):
    width = 600
    height = 400
    imgResize = cv.resize(image, (width, height),
                          interpolation=cv.INTER_LINEAR)
    return imgResize
