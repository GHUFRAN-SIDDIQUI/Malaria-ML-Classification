import numpy as np
from PIL import Image, ImageFilter
import os
import random
import cv2 as cv

def cv2topil(img):
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    return Image.fromarray(img)

dst_folder_name = "Preprocessed_Dataset"
os.makedirs(dst_folder_name, exist_ok=True)

def crop_black_bg(src_folder, test_file):
    img = cv.imread(f'{src_folder}//' + test_file)
    grayscale = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, thresholded = cv.threshold(grayscale, 0, 255, cv.THRESH_OTSU)

    bbox = cv.boundingRect(thresholded)
    x, y, w, h = bbox
    foreground = img[y:y+h, x:x+w]
    cv.imwrite(dst_folder_name + "//" + test_file, foreground)

    print("Cropped " + test_file)

def resize_image(src_folder, test_file):
    img = cv.imread(f'{src_folder}//' + test_file)
    img = cv2topil(img)
    img = img.resize((128, 128))
    img.save(dst_folder_name + "//" + test_file)
    print("Resized " + test_file)

for file in os.listdir('Balanced_Dataset'):
    crop_black_bg('Balanced_Dataset' , file)