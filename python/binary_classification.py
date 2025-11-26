import tensorflow as tf
from matplotlib import pyplot
from os.path import join
from os import makedirs
import sys

DATASET_PATH = "dataset-folder"
BATCH_SIZE = 32

# ------------------------- UNCOMMENT THE BLOCK TO DISABLE GPU -------------------------
# ------------------------- HAVING GPU ENABLED WILL RESULT IN FASTER TRAINING -----------
# ------------------------- DO NOT UNCOMMENT UNLESS STRICTLY NECESSARY ------------------
# from os import environ
# environ["CUDA_VISIBLE_DEVICES"] = "-1"
# -------------------------------------------------------------------------------------


def one_block_vgg():
    model = tf.keras.Sequential()

    # 1 VGG Style Block

    # each block will have a convolutional layer of multiple 3x3 filters with a maxPooling Layer
    convolutionalLayer = tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        kernel_initializer="he_uniform",
        padding="same",
        input_shape=(200, 200, 3),
    )
    maxPoolingLayer = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(convolutionalLayer)
    model.add(maxPoolingLayer)

    model.add(tf.keras.layers.Flatten())
    model.add(
        tf.keras.layers.Dense(128, activation="relu", kernel_initializer="he_uniform")
    )

    # output layer having 1 node for binary classification
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))

    # perform sgd using binary cross entropy as loss fn
    opt = tf.keras.optimizers.SGD(lr=0.01, momentum=0.9)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def two_block_vgg():
    model = tf.keras.Sequential()

    # 1 VGG Style Block

    # each block will have a convolutional layer of multiple 3x3 filters with a maxPooling Layer
    convolutionalLayer1 = tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        kernel_initializer="he_uniform",
        padding="same",
        input_shape=(200, 200, 3),
    )
    maxPoolingLayer = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(convolutionalLayer1)
    model.add(maxPoolingLayer)

    convolutionalLayer2 = tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", kernel_initializer="he_uniform", padding="same"
    )
    model.add(convolutionalLayer2)
    maxPoolingLayer2 = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(maxPoolingLayer2)

    model.add(tf.keras.layers.Flatten())
    model.add(
        tf.keras.layers.Dense(128, activation="relu", kernel_initializer="he_uniform")
    )

    # output layer having 1 node for binary classification
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))

    # perform sgd using binary cross entropy as loss fn
    opt = tf.keras.optimizers.SGD(lr=0.01, momentum=0.9)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def three_block_vgg():
    model = tf.keras.Sequential()

    # 1 VGG Style Block

    # each block will have a convolutional layer of multiple 3x3 filters with a maxPooling Layer
    convolutionalLayer1 = tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        kernel_initializer="he_uniform",
        padding="same",
        input_shape=(200, 200, 3),
    )
    maxPoolingLayer = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(convolutionalLayer1)
    model.add(maxPoolingLayer)

    convolutionalLayer2 = tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", kernel_initializer="he_uniform", padding="same"
    )
    model.add(convolutionalLayer2)
    maxPoolingLayer2 = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(maxPoolingLayer2)

    convolutionalLayer3 = tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu", kernel_initializer="he_uniform", padding="same"
    )
    model.add(convolutionalLayer3)
    maxPoolingLayer3 = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(maxPoolingLayer3)

    model.add(tf.keras.layers.Flatten())
    model.add(
        tf.keras.layers.Dense(128, activation="relu", kernel_initializer="he_uniform")
    )

    # output layer having 1 node for binary classification
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))

    # perform sgd using binary cross entropy as loss fn
    opt = tf.keras.optimizers.SGD(lr=0.01, momentum=0.9)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def three_block_vgg_with_dropout_layer():
    model = tf.keras.Sequential()

    # 1 VGG Style Block

    # each block will have a convolutional layer of multiple 3x3 filters with a maxPooling Layer
    convolutionalLayer1 = tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        kernel_initializer="he_uniform",
        padding="same",
        input_shape=(200, 200, 3),
    )
    maxPoolingLayer = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(convolutionalLayer1)
    model.add(maxPoolingLayer)
    model.add(tf.keras.layers.Dropout(0.2))

    convolutionalLayer2 = tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", kernel_initializer="he_uniform", padding="same"
    )
    model.add(convolutionalLayer2)
    maxPoolingLayer2 = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(maxPoolingLayer2)
    model.add(tf.keras.layers.Dropout(0.2))

    convolutionalLayer3 = tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu", kernel_initializer="he_uniform", padding="same"
    )
    model.add(convolutionalLayer3)
    maxPoolingLayer3 = tf.keras.layers.MaxPooling2D((2, 2))
    model.add(maxPoolingLayer3)
    model.add(tf.keras.layers.Dropout(0.2))

    model.add(tf.keras.layers.Flatten())
    model.add(
        tf.keras.layers.Dense(128, activation="relu", kernel_initializer="he_uniform")
    )

    # output layer having 1 node for binary classification
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))

    # perform sgd using binary cross entropy as loss fn
    opt = tf.keras.optimizers.SGD(lr=0.01, momentum=0.9)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return model

def vgg_19():
    model = tf.keras.applications.VGG19(
        include_top=False, input_shape=(200, 200, 3), weights="imagenet"
    )

    for layer in model.layers:
        layer.trainable = False

    model.add(tf.keras.layers.Flatten())
    model.add(
        tf.keras.layers.Dense(128, activation="relu", kernel_initializer="he_uniform")
    )

    # output layer having 1 node for binary classification
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))

    # perform sgd using binary cross entropy as loss fn
    opt = tf.keras.optimizers.SGD(lr=0.01, momentum=0.9)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def plot_training(history, modelName):
    pyplot.subplot(211)
    pyplot.title("Cross Entropy Loss")
    pyplot.plot(history.history["loss"], color="blue", label="train")
    pyplot.plot(history.history["val_loss"], color="red", label="test")

    pyplot.subplot(212)
    pyplot.title("Classification Accuracy")
    pyplot.plot(history.history["accuracy"], color="blue", label="train")
    pyplot.plot(history.history["val_accuracy"], color="red", label="test")

    makedirs("plots", exist_ok=True)

    pyplot.savefig(join("plots", f"crossEntropyLoss_plot_{modelName}.png"))
    pyplot.close()


def execute_model(model, modelName, device):
    with tf.device(device):
        print("Executing Model: ", modelName)
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1.0 / 255.0,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
        )  # transforms pixel values between 0 and 1
        print("Created Image Data Generator")
        train_it = datagen.flow_from_directory(
            f"{DATASET_PATH}/train/",
            class_mode="binary",
            batch_size=BATCH_SIZE,
            target_size=(200, 200),
        )
        test_it = datagen.flow_from_directory(
            f"{DATASET_PATH}/test/",
            class_mode="binary",
            batch_size=BATCH_SIZE,
            target_size=(200, 200),
        )
        print("Created Train and Test Data Generators")

        # model = one_block_vgg()
        print("Starting Training")
        history = model.fit(
            train_it,
            steps_per_epoch=train_it.samples // train_it.batch_size,
            validation_data=test_it,
            validation_steps=test_it.samples // test_it.batch_size,
            epochs=10,
            verbose=1,
        )
        print("Training Complete")
        print("Evaluating Model")
        _, acc = model.evaluate_generator(test_it, steps=len(test_it), verbose=1)
        print(f"Accuracy for model {modelName} > {round(acc*100.0, 2)}")

        plot_training(history=history, modelName=modelName)


print("Num GPUs Available: ", len(tf.config.list_physical_devices("GPU")))

num_args = len(sys.argv)
if num_args == 1:
    print("Please provide a model name")
    exit()

model_name = sys.argv[1]
if model_name == "oneBlockVgg":
    model = one_block_vgg()
elif model_name == "twoBlockVgg":
    model = two_block_vgg()
elif model_name == "threeBlockVgg":
    model = three_block_vgg()
elif model_name == "threeBlockVggWithDropoutLayer":
    model = three_block_vgg_with_dropout_layer()
elif model_name == "vgg19":
    model = vgg_19()
else:
    print("Either the model name is incorrect or the model is not implemented yet")
    print("List of implemented models: oneBlockVgg, twoBlockVgg, threeBlockVgg, threeBlockVggWithDropoutLayer, vgg19")
    exit()

device_name = '/gpu:0'

if num_args == 3:
    device_name = '/cpu:0' if sys.argv[2] == 'cpu' else device_name

execute_model(model=model, modelName=model_name, device=device_name)
