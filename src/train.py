import json
from src.data_loader import load_data
from src.model import build_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

def plot_history(history):
    plt.plot(history.history['accuracy'], label='train')
    plt.plot(history.history['val_accuracy'], label='val')
    plt.legend()
    plt.title("Accuracy")
    plt.show()

def train_model():

    train_data, val_data = load_data("data/train", "data/val")

    model = build_model(train_data.num_classes)

    callbacks = [
        EarlyStopping(patience=3, restore_best_weights=True),
        ModelCheckpoint("model/model.h5", save_best_only=True)
    ]

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=15,
        callbacks=callbacks
    )

    # Save class labels
    with open("model/classes.json", "w") as f:
        json.dump(train_data.class_indices, f)

    return model, history