import tensorflow as tf
from PIL import Image
import numpy as np

# Load pre-trained model
model = tf.keras.applications.MobileNetV2(weights='imagenet')

# Load and prepare image
img = Image.open('image.jpg').resize((224, 224))
x = tf.keras.preprocessing.image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

# Predict
preds = model.predict(x)
decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=3)[0]
print(decoded)
