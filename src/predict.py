import json
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

model = tf.keras.models.load_model("model/model.h5")

with open("model/classes.json", "r") as f:
    class_indices = json.load(f)

class_names = {v: k for k, v in class_indices.items()}

def predict_image(image):

    image = image.resize((224,224))
    image = np.array(image)
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)

    pred = model.predict(image)
    class_id = np.argmax(pred)
    confidence = pred[0][class_id]

    return class_names[class_id], confidence, pred[0]