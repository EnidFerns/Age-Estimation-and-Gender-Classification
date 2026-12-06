import json
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

SEED = 0
IMG_SIZE = (128, 128)
BATCH_SIZE = 64

AUTOTUNE = tf.data.AUTOTUNE



def load_paths():
    with open("config.json", "r") as file:
        config = json.load(file)

    if "google.colab" in sys.modules:
        from google.colab import drive
        drive.mount('/content/drive')
        return config["colab_paths"]

    return config["local_paths"]

DATA_DIR = load_paths()

def plot_training_history(hist):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # gender classification loss
    axes[0, 0].plot(hist.history['gender_loss'], label='Training Loss')
    axes[0, 0].plot(hist.history['val_gender_loss'], label='Validation Loss')
    axes[0, 0].set_title('Gender Classification Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()

    # gender classification accuracy
    axes[0, 1].plot(hist.history['gender_accuracy'], label='Training Accuracy')
    axes[0, 1].plot(hist.history['val_gender_accuracy'], label='Validation Accuracy')
    axes[0, 1].set_title('Gender Classification Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()

    # age estimation loss
    axes[1, 0].plot(hist.history['age_loss'], label='Training Loss')
    axes[1, 0].plot(hist.history['val_age_loss'], label='Validation Loss')
    axes[1, 0].set_title('Age Estimation Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()

    # age estimation MAE
    axes[1, 1].plot(hist.history['age_mae'], label='Training MAE')
    axes[1, 1].plot(hist.history['val_age_mae'], label='Validation MAE')
    axes[1, 1].set_title('Age Estimation MAE')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('MAE')
    axes[1, 1].legend()

    plt.tight_layout()
    plt.show()


# Create an image loading function
def load_image(path, age, gender):

    # Read compressed image file
    image = tf.io.read_file(path)

    # Decode JPEG into RGB pixel values
    image = tf.io.decode_jpeg(
        image,
        channels=3
    )

    # Ensure consistent image dimensions
    image = tf.image.resize(
        image,
        IMG_SIZE
    )

    # Keep pixel values in [0, 255]
    image = tf.cast(image, tf.float32)

    # Prepare target values
    age = tf.reshape(
        tf.cast(age, tf.float32), (1,)
    )

    gender = tf.reshape(
        tf.cast(gender, tf.float32), (1,)
    )

    return image, {
        "age_output": age,
        "gender_output": gender
    }


# Create a reusable dataset function
def create_dataset(data, training=False):

    paths = [
        str(DATA_DIR / path)
        for path in data["filepath"]
    ]

    ages = data["age"].to_numpy(
        dtype=np.float32
    )

    genders = data["gender"].to_numpy(
        dtype=np.float32
    )

# tf.data.Dataset - Load images when needed, supports batching and parallel processing
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, ages, genders)
    )

    # Shuffle training samples only
    if training:

        dataset = dataset.shuffle(
            buffer_size=len(data),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    # Load images and labels
    dataset = dataset.map(
        load_image,
        num_parallel_calls=AUTOTUNE
    )

    # Create batches
    dataset = dataset.batch(BATCH_SIZE)

    # Prepare subsequent batches
    dataset = dataset.prefetch(AUTOTUNE)

    return dataset

# data augmentation
data_augmentation = Sequential([
    layers.RandomFlip("horizontal", seed = SEED),
    layers.RandomRotation(0.05, seed = SEED, fill_mode='nearest'),
    layers.RandomZoom(-0.05, 0.05, seed = SEED,fill_mode='nearest'),
    # layers.RandomTranslation(0.02, fill_mode = "nearest"),
    layers.RandomContrast(0.01, seed = SEED),
    layers.RandomHue(0.05,  seed = SEED),
    # layers.RandomBrightness(0.001),
], name="data_augmentation")