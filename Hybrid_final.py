from sklearn.svm import SVC
import tensorflow as tf
import numpy as np
from tensorflow import keras
from keras.models import Model, Sequential
from keras.utils import plot_model
from keras.layers import Conv2D, MaxPooling2D, InputLayer, GlobalAveragePooling2D, AveragePooling2D, Dense, Dropout, Activation, Flatten, BatchNormalization, Concatenate
from keras.optimizers import Adam, Adamax
from keras.metrics import CategoricalCrossentropy, BinaryCrossentropy
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import joblib


print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))


# Hyperparameters
learning_rate = 0.00004
epochs = 100
batch_size = 16
# initializer = keras.initializers.GlorotNormal
image_size = (200, 200)


model = Sequential()


# Convolutional Layer 1
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(
    200, 200, 3), kernel_initializer=keras.initializers.random_normal))
model.add(MaxPooling2D((2, 2), strides=2))


# Convolutional Layer 2
model.add(Conv2D(64, (3, 3), activation='relu',
          kernel_initializer=keras.initializers.HeNormal))
model.add(MaxPooling2D((2, 2), strides=2))


# Convolutional Layer 3
model.add(Conv2D(64, (3, 3), activation='relu',
          kernel_initializer=keras.initializers.HeNormal))
model.add(MaxPooling2D((2, 2), strides=2))


# Convolutional Layer 4
model.add(Conv2D(64, (3, 3), activation='relu',
          kernel_initializer=keras.initializers.HeNormal))
model.add(MaxPooling2D((2, 2), strides=2))


# Flatten the output from convolutional layers
model.add(Flatten())


# Fully Connected Layer 1
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))  # Dropout layer for regularization


# Output layer with sigmoid activation for binary classification
model.add(Dense(1, activation='sigmoid'))


model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),  # You can choose other optimizers like SGD or RMSprop
              loss='binary_crossentropy',  # Use appropriate loss function for your task
              metrics=['accuracy'])
early_stopping = EarlyStopping(
    monitor='val_loss', patience=5, restore_best_weights=True)


model.summary()


X_train = np.load('train_cells.npy')
y_train = np.load('train_labels.npy')
X_test = np.load('test_cells.npy')
y_test = np.load('test_labels.npy')


def load_data(trainX, trainY, testX, testY, batch_size):

    train_datagen = ImageDataGenerator(validation_split=0.1)
    test_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow(
        trainX, trainY, batch_size=batch_size, subset="training")
    val_generator = train_datagen.flow(
        trainX, trainY, batch_size=batch_size, subset="validation")
    test_generator = test_datagen.flow(
        testX, testY, batch_size=batch_size, shuffle=False)

    return train_generator, test_generator, val_generator


train, test, val = load_data(X_train, y_train, X_test, y_test, batch_size)


history = model.fit(train, epochs=epochs, batch_size=batch_size,
                    validation_data=val, callbacks=[early_stopping])


model.layers.pop()
model.summary()
inter = []
inter = model.predict(X_train)
clf = SVC(kernel='linear')
clf.fit(inter, y_train)


results = model.predict(test, batch_size=batch_size)
results = clf.predict(results)


results = (results >= 0.5).astype(int).flatten()


classes = ['clean', 'infected']


# Calculate the confusion matrix
cm = confusion_matrix(y_test, results)


# Calculate the classification report
clr = classification_report(y_test, results, target_names=classes)


print("Classification Report:\n----------------------\n", clr)
print("Confusion Matrix:\n", cm)


print("If you want to save, type 'save': ")
s = input()
if s == "save":
    print("Enter Name: ")
    x = input()
    joblib.dump(clf, f"{x}.pkl")
    model.save(f"{x}.h5")
    print(f"file saved by name '{x}.h5' and '{x}.pkl")
