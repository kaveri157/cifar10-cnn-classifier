
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# Load CIFAR-10 dataset
print("Loading CIFAR-10 dataset...")

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()

# Normalize images
train_images = train_images.astype("float32") / 255.0
test_images = test_images.astype("float32") / 255.0

# Class names
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Build CNN model
model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Model summary
model.summary()

# Train model
print("\nTraining CNN model...")

history = model.fit(
    train_images,
    train_labels,
    epochs=3,
    batch_size=64,
    validation_data=(test_images, test_labels)
)

# Evaluate model
loss, accuracy = model.evaluate(test_images, test_labels)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("CNN Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()

# Loss graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("CNN Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

# Test one image
img = test_images[0]
actual_class = int(test_labels[0][0])

plt.figure(figsize=(4, 4))
plt.imshow(img)
plt.title("Actual: " + class_names[actual_class])
plt.axis("off")
plt.show()

# Predict image
prediction = model.predict(
    np.expand_dims(img, axis=0),
    verbose=0
)

predicted_class = int(np.argmax(prediction[0]))
confidence = float(np.max(prediction[0])) * 100

print("\nImage Classification Result")
print("Actual Class:", class_names[actual_class])
print("Predicted Class:", class_names[predicted_class])
print("Confidence:", round(confidence, 2), "%")

print("\nCNN Image Classification Completed Successfully!")
