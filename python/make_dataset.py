import os
from os import makedirs, listdir
from shutil import copyfile
import random
from random import seed
import pandas as pd

df = pd.read_excel('Malaria Data Labelling.xlsx')
df.rename(columns={ df.columns[0]: "Image_Name", df.columns[1]: "Is_Malaria", df.columns[3]: "Species_Name" }, inplace = True)
df.set_index("Image_Name", drop=False, inplace=True)
df.head(10)

def classifier(fileName):
    if(df.loc[fileName]['Is_Malaria'] == 'Yes'):
        return 'infected'
    elif(df.loc[fileName]['Is_Malaria'] == 'No'):
        return 'clean'
    return None

def make_dataset(src_folder, dst_folder, labeldirs):
    makedirs(dst_folder,    exist_ok=True)
    dataset_home=f'{dst_folder}'
    makedirs(dataset_home, exist_ok=True)
    subdirs = ['train', 'test']
    for subdir in subdirs:
    # create label subdirectories
        for labldir in labeldirs:
            newdir = os.path.join(dataset_home, subdir, labldir)
            makedirs(newdir, exist_ok=True)
    # seed random number generator
    seed(1)
    # define ratio of pictures to use for validation
    val_ratio = 0.25
    # copy training dataset images into subdirectories
    src_directory = f'{src_folder}'
    clean = 0
    infected = 0
    errors = 0
    for file in listdir(src_directory):
        src = os.path.join(src_directory, file)
        dst_dir = 'train'
        if random.random() < val_ratio:
            dst_dir = 'test'
        fileName = file.split('.')[0]
    #     classifier(fileName, 'clean')
    #     break
        
        if classifier(fileName) == 'clean':
            clean+=1
            dst = os.path.join(dataset_home, dst_dir, 'clean', file)
            copyfile(src, dst)
        elif classifier(fileName) == 'infected':
            infected+=1
            dst = os.path.join(dataset_home, dst_dir, 'infected', file)
            copyfile(src, dst)
        elif classifier(fileName) == None:
            errors+=1
            print("Error classifying file : ", file)
    print(f'clean = {clean} infected = {infected} error = {errors}')

make_dataset('Preprocessed_Dataset', 'dataset-folder', ['clean', 'infected'])