import os
import time
import cv2
from cv2 import cvtColor
import numpy as np
from colorama import Fore
from database_helper import DBHelper
from utils import cvtToRGB, cvtToHSV


# Load all images
def load_image(dirname="colors_class"):
    dir_paths = ['maroon', 'orange', 'red', 'yellow']
    images_collection = []

    i = 0
    for dir_path in dir_paths:
        images_found = []
        for file_image in os.listdir("/".join((dirname, dir_path))):
            images_found.append("/".join((dirname, dir_path, file_image)))
        images_collection.append(images_found)
        i += 1
    return images_collection


def storeToDatabase(images):
    db = DBHelper("store/car_dataset_db.db")

    db.dropTable("tb_ekstraksi_ciri")

    db.create("tb_ekstraksi_ciri", [
        "id INTEGER PRIMARY KEY AUTOINCREMENT",
        "nama_citra TEXT",
        "red REAL",
        "green REAL",
        "blue REAL",
        "hue REAL",
        "saturation REAL",
        "value REAL",
        "label TEXT",
    ])

    # db.deleteDataTable("tb_ekstraksi_ciri")

    for image_in_class in images:
        for image in image_in_class:
            params = str(tuple(image))

            # Save to database
            db.table("tb_ekstraksi_ciri").insertOne(
                columns="(nama_citra,red,green,blue,hue,saturation,value,label)", params=params)

    db.close()


# Load images
images_collection = load_image()

# Image class
image_class = ['maroon', 'orange', 'red', 'yellow']

# Hasil perhitungan rata-rata dari RGB dan HSV
image_features_collection = []


print("> Start color extract")
time_start = time.time()
i = 0   # idx class
n = 0   # count images
for images in images_collection:
    # Hasil dari tiap kelas warna
    result_img_col = []

    j = 1   # count image in class
    for image in images:
        result = []

        image = cv2.imread(image)

        # Resize image to 600x400
        image = cv2.resize(image, (600, 400), interpolation=cv2.INTER_LINEAR)

        # Get ROI image
        height, width, channels = image.shape
        roi_start = 0.35
        roi_start_hz = 0.3
        roi_end = 0.7
        roi = image[int(height*roi_start):int(height*roi_end),
                    int(width*roi_start_hz):int(width*roi_end), :]

        # Save image roi
        file_name = "img_" + image_class[i] + "_" + str(j) + ".jpg"
        cv2.imwrite("/".join(["roi_class", image_class[i], file_name]), roi)
        result.append(file_name)

        # Convert to RGB
        image = cvtToRGB(roi)

        # Ambil nilai R-G-B
        layer_R = roi[:, :, 0]
        layer_G = roi[:, :, 1]
        layer_B = roi[:, :, 2]

        # Hitung rata-rata dari masing-masing R-G-B
        avg_R = np.mean(layer_R, dtype=np.float32)
        avg_G = np.mean(layer_G, dtype=np.float32)
        avg_B = np.mean(layer_B, dtype=np.float32)
        result.append(avg_R)
        result.append(avg_G)
        result.append(avg_B)

        # Convert RGB to HSV
        roi_hsv = cvtToHSV(roi)

        roi_H = roi_hsv[:, :, 0]
        roi_S = roi_hsv[:, :, 1]
        roi_V = roi_hsv[:, :, 2]

        # Hitung rata-rata dari masing-masing H-S-V
        avg_H = np.mean(roi_H, dtype=np.float32)
        avg_S = np.mean(roi_S, dtype=np.float32)
        avg_V = np.mean(roi_V, dtype=np.float32)
        result.append(avg_H)
        result.append(avg_S)
        result.append(avg_V)

        # Append class dari image
        result.append(image_class[i])
        # Simpan ke dalam list
        result_img_col.append(result)
        n += 1
        j += 1
    # break
    # Simpan ke dalam list hasil perhitungan rata-rata
    image_features_collection.append(result_img_col)
    i += 1


time_end = time.time() - time_start
print("> Extract color finished : %ss" % round(time_end, 3))
print("> Total citra :", Fore.GREEN + str(n) + Fore.RESET)

# Save to Json file
storeToDatabase(image_features_collection)
