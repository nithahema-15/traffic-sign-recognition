import json
import numpy as np
import tensorflow as tf
from PIL import Image
import sys

# Load model
model = tf.keras.models.load_model("models/saved_model")

# Load class names
with open("models/class_names.json", "r") as file:
    class_names = json.load(file)

# Get image path from terminal
image_path = sys.argv[1]

# Open image
image = Image.open(image_path).convert("RGB")

# Resize to model input size
image = image.resize((32, 32))

# Convert image to array
array = np.array(image).astype(np.float32) / 255.0
array = np.expand_dims(array, axis=0)

# Predict
prediction = model.predict(array, verbose=0)[0]

# Get result
index = int(np.argmax(prediction))
confidence = float(prediction[index])

# Show output
print("\n================================")
print("Traffic Sign Prediction")
print("================================")
print(f"Predicted Sign : {class_names[str(index)]}")
print(f"Confidence     : {confidence:.4f}")