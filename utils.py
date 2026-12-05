import json
import sys
import matplotlib.pyplot as plt
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

SEED = 0

def load_paths():
    with open("config.json", "r") as file:
        config = json.load(file)

    if "google.colab" in sys.modules:
        from google.colab import drive
        drive.mount('/content/drive')
        return config["colab_paths"]

    return config["local_paths"]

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
    
    

# data augmentation
data_augmentation = Sequential([
    layers.RandomFlip("horizontal", seed = SEED),
    layers.RandomRotation(0.03, seed = SEED, fill_mode='nearest'),
    layers.RandomZoom(-0.05, 0.05, seed = SEED,fill_mode='nearest'),
    # layers.RandomTranslation(0.02, fill_mode = "nearest"),
    layers.RandomContrast(0.01, seed = SEED),
    layers.RandomHue(0.05,  seed = SEED),
    # layers.RandomBrightness(0.001),
], name="data_augmentation")