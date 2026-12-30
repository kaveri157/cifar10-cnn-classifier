"""Classify one image: python predict.py path/to/image.jpg"""
import sys

import numpy as np
import tensorflow as tf

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python predict.py <image_path>")

    model = tf.keras.models.load_model("cifar10_cnn.keras")
    img = tf.keras.utils.load_img(sys.argv[1], target_size=(32, 32))
    x = tf.keras.utils.img_to_array(img)[np.newaxis] / 255.0

    probs = model.predict(x, verbose=0)[0]
    best = int(np.argmax(probs))
    print(f"Prediction: {CLASS_NAMES[best]} ({probs[best]:.1%})")


if __name__ == "__main__":
    main()
