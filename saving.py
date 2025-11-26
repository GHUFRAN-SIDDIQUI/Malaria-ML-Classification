import cv2
import os
from PIL import Image
from sklearn.utils import shuffle
from os import environ
import numpy as np


def save_train(dir):
    
    clean_path = os.path.join(dir,'clean')
    infected_path = os.path.join(dir,'infected')

    clean = os.listdir(clean_path)
    infected = os.listdir(infected_path)

    data = []
    labels = []
    for i in infected:
        try:
            print(i)
            image = cv2.imread(os.path.join(infected_path, i))
            image_array = Image.fromarray(image , 'RGB')
            resize_img = image_array.resize((200 , 200))
            data.append(np.array(resize_img))
            '''rotated45 = resize_img.rotate(45)
            rotated75 = resize_img.rotate(75)
            blur = cv2.blur(np.array(resize_img) ,(10,10))
            data.append(np.array(resize_img))
            data.append(np.array(rotated45))
            data.append(np.array(rotated75))
            data.append(np.array(blur))
            labels.append(1)
            labels.append(1)
            labels.append(1)'''
            labels.append(1)
            
        except AttributeError:
            print('')
        
    for u in clean:
        try:
            image = cv2.imread(os.path.join(clean_path, u))
            image_array = Image.fromarray(image , 'RGB')
            resize_img = image_array.resize((200 , 200))
            data.append(np.array(resize_img))
            '''rotated45 = resize_img.rotate(45)
            rotated75 = resize_img.rotate(75)
            #blur = cv2.blur(np.array(resize_img) ,(10,10))
            data.append(np.array(resize_img))
            data.append(np.array(rotated45))
            data.append(np.array(rotated75))
            #data.append(np.array(blur))
            labels.append(0)
            labels.append(0)
            labels.append(0)'''
            labels.append(0)
            
        except AttributeError:
            print('')
    cells = np.array(data)
    labels = np.array(labels)
    # Shuffle the data
    cells, labels = shuffle(cells, labels)

    cells = cells.astype(np.float32)
    labels = labels.astype(np.int32)
    cells = cells/255
    np.save('train_cells2' , cells)
    np.save('train_labels2' ,labels)

    return cells,labels

def save_test(dir):
    
    clean_path = os.path.join(dir,'clean')
    infected_path = os.path.join(dir,'infected')

    clean = os.listdir(clean_path)
    infected = os.listdir(infected_path)

    data = []
    labels = []
    for i in infected:
        try:
            print(i)
            image = cv2.imread(os.path.join(infected_path, i))
            image_array = Image.fromarray(image , 'RGB')
            resize_img = image_array.resize((200 , 200))
            #rotated45 = resize_img.rotate(45)
            #rotated75 = resize_img.rotate(75)
            #blur = cv2.blur(np.array(resize_img) ,(10,10))
            data.append(np.array(resize_img))
            #data.append(np.array(rotated45))
            #data.append(np.array(rotated75))
            #data.append(np.array(blur))
            labels.append(1)
            #labels.append(1)
            #labels.append(1)
            #labels.append(1)
            
        except AttributeError:
            print('')
        
    for u in clean:
        try:
            image = cv2.imread(os.path.join(clean_path, u))
            image_array = Image.fromarray(image , 'RGB')
            resize_img = image_array.resize((200 , 200))
            #rotated45 = resize_img.rotate(45)
            #rotated75 = resize_img.rotate(75)
            #blur = cv2.blur(np.array(resize_img) ,(10,10))
            data.append(np.array(resize_img))
            #data.append(np.array(rotated45))
            #data.append(np.array(rotated75))
            #data.append(np.array(blur))
            labels.append(0)
            #labels.append(0)
            #labels.append(0)
            #labels.append(0)
            
        except AttributeError:
            print('')
    cells = np.array(data)
    labels = np.array(labels)
    # Shuffle the data
    cells, labels = shuffle(cells, labels)

    cells = cells.astype(np.float32)
    labels =labels.astype(np.int32)
    cells = cells/255

    np.save('test_cells2' , cells)
    np.save('test_labels2' , labels)

    return cells,labels

train_dir = 'Malaria-Classification/dataset-folder/train/'
test_dir = 'Malaria-Classification/dataset-folder/test/'

X_train, y_train= save_train(train_dir)
X_val, y_val = save_test(test_dir)