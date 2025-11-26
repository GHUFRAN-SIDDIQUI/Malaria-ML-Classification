#import statements
import os
from os import listdir, makedirs
import pandas as pd
import random
import shutil
from random import seed
from shutil import copyfile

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

def make_class_folders(foldername, classname):
    makedirs(f"{foldername}")
    for file in listdir("Malaria_Slides/"):
        src = "Malaria_Slides//" + file
        dst_dir = f"{foldername}//"
        fileName = file.split(".")[0]
        if classifier(fileName=fileName) == classname:
            dst = dst_dir + file
            copyfile(src, dst)
    print("Folder " + foldername + " created.")
    print("Number of " + classname + " files: " + str(len(os.listdir(foldername))))

def delete_files_randomly(folder, number_of_files_to_delete):
    files = os.listdir(folder)
    for file in random.sample(files, number_of_files_to_delete):
        os.remove(os.path.join(folder, file))
    print("Number of files deleted: " + str(number_of_files_to_delete))

def make_balanced_dataset():
    makedirs("Balanced_Dataset")
    for file in listdir("Clean_Slides/"):
        src = "Clean_Slides//" + file
        dst_dir = "Balanced_Dataset//"
        dst = dst_dir + file
        copyfile(src, dst)
    for file in listdir("Infected_Slides/"):
        src = "Infected_Slides//" + file
        dst_dir = "Balanced_Dataset//"
        dst = dst_dir + file
        copyfile(src, dst)
    print("Balanced dataset created.")
    print("Number of files in Balanced_Dataset: " + str(len(os.listdir("Balanced_Dataset"))))

def remove_non_empty_folder(folder_path):
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
        print("Folder " + folder_path + " removed.")

make_class_folders("Clean_Slides", "clean")
make_class_folders("Infected_Slides", "infected")

delete_files_randomly("Infected_Slides", 1380)

make_balanced_dataset()

remove_non_empty_folder("Clean_Slides")
remove_non_empty_folder("Infected_Slides")

