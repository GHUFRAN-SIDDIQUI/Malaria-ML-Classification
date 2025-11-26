from __future__ import absolute_import, division, print_function
import numpy as np
from sklearn.model_selection import KFold
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from keras.models import Model
from sklearn.naive_bayes import GaussianNB
from keras.callbacks import EarlyStopping
from keras.models import Sequential
from keras.layers import (
    Dense,
    Activation,
    Dropout,
    Flatten,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    LeakyReLU
)
from tensorflow.keras import regularizers
from sklearn.utils import shuffle
from keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

from os import environ
environ["CUDA_VISIBLE_DEVICES"] = "0"

learning_rate = 0.001
def create_custom_cnn(input_shape):
    model = models.Sequential()

    # Convolutional Layer 1
    model.add(Conv2D(filters=32, input_shape=(200, 200, 3), kernel_size=(3, 3), padding='same', 
                     kernel_initializer='lecun_normal'))
    model.add(LeakyReLU(alpha=0.01))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Convolutional Layer 2
    model.add(Conv2D(filters=64, kernel_size=(3, 3), padding='same', 
                     kernel_initializer='lecun_normal'))
    model.add(LeakyReLU(alpha=0.01))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Convolutional Layer 3
    model.add(Conv2D(filters=128, kernel_size=(3, 3), padding='same', 
                     kernel_initializer='lecun_normal'))
    model.add(LeakyReLU(alpha=0.01))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Flattening the output of the convolutional layers to feed into the dense layers
    model.add(Flatten())

    # Dense Layer 1
    model.add(Dense(units=256,kernel_initializer='glorot_uniform'))
    model.add(Dropout(0.5))
    model.add(LeakyReLU(alpha=0.01))

    # Dense Layer 2
    model.add(Dense(units=128,kernel_initializer='glorot_uniform'))
    model.add(Dropout(0.5))
    model.add(LeakyReLU(alpha=0.01))

    # Output Layer
    model.add(Dense(units=1, activation='sigmoid', 
                    kernel_initializer='glorot_uniform'))

    # Compile model
    model.compile(optimizer=keras.optimizers.Adam(
    learning_rate=learning_rate), loss='binary_crossentropy', metrics=['accuracy'])
    early_stopping = EarlyStopping(
    monitor='val_loss', patience=7, restore_best_weights=True)
    return model


def load_data(trainX, trainY, testX, testY, batch_size):

    train_datagen = ImageDataGenerator(validation_split=0.1)
    test_datagen = ImageDataGenerator()
    trainX, trainY = shuffle(trainX, trainY, random_state=0)
    train_generator = train_datagen.flow(
        trainX, trainY, batch_size=batch_size, subset="training", shuffle=True)
    val_generator = train_datagen.flow(
        trainX, trainY, batch_size=batch_size, subset="validation", shuffle=True)
    test_generator = test_datagen.flow(
        testX, testY, batch_size=batch_size, shuffle=False)

    return train_generator, test_generator, val_generator

def evaluate_model(model, test_generator):
    _, acc = model.evaluate_generator(test_generator, steps=len(test_generator), verbose=1)
    return acc

def cm_cr(test_gen, model):
    preds=model.predict(test_gen)    
    preds = (preds >= 0.5).astype(int)
    labels=test_gen.labels
    classes=list(test_gen.class_indices.keys()) # ordered lst of class names 
    pred_list=[ ] # will store the predicted classes here
    true_list=[]
    for i, p in enumerate (preds):
        #print(i)
        #print(p)
        if p[0] == 1:
            pred_class = classes[1]  # Class 1
        else:
            pred_class = classes[0]  # Class 0
        pred_list.append(pred_class)
        true_list.append(classes[labels[i]])
    y_pred=np.array(pred_list)
    y_true=np.array(true_list)
    print(y_pred)
    print(y_true)
    clr = classification_report(y_true, y_pred, target_names=classes)
    print("Classification Report:\n----------------------\n", clr)
    cm = confusion_matrix(y_true, y_pred )        
    print(cm)


if __name__ == "__main__":
    train_dir = 'train/images'
    test_dir = 'validation/images'
    batch_size = 32
    input_size = (200, 200)

    X_train = np.load('train_augcells2.npy')
    y_train = np.load('train_auglabels2.npy')
    X_test = np.load('test_augcells2.npy')
    y_test = np.load('test_auglabels2.npy')

    print("X_train shape:", X_train.shape)

    # Create the AlexNet model
    model = create_custom_cnn(input_size)

    # Load and preprocess the data    
    train, test, val = load_data(X_train, y_train, X_test, y_test, batch_size)
    
    # Train the model on Alex Net
    history = model.fit(
            train,
            validation_data=test,
            epochs=75,
            verbose=1,
            )

#Confution Matrix and Classification Report

# Create a mapping of class indices to class labels (if needed)
#cm_cr(test_it, alexnet_model)
#evaluate_model(model,test)
#results = model.predict(test, batch_size=batch_size)
# results = clf.predict(results)


#results = (results >= 0.5).astype(int).flatten()
#classes = ['Infected', 'Healthy']
# Calculate the confusion matrix
    feature_extractor = Model(inputs=model.input, outputs=model.get_layer('last_conv_layer').output)
    train_features = feature_extractor.predict(train)
    test_features = feature_extractor.predict(test)

    # Train Naive Bayes Classifier
    nb_classifier = GaussianNB()
    nb_classifier.fit(train_features, y_train)

    # Predict using Naive Bayes
    nb_predictions = nb_classifier.predict(test_features)
    nb_predictions = (nb_predictions >= 0.5).astype(int)

    # Calculate the confusion matrix and classification report
    cm = confusion_matrix(y_test, nb_predictions)
    clr = classification_report(y_test, nb_predictions, target_names=['Infected', 'Healthy'])

    print("Classification Report:\n----------------------\n", clr)
    print("Confusion Matrix:\n", cm)






    

