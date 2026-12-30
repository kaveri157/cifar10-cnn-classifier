"""Train and evaluate a CNN on CIFAR-10."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

SEED = 42
EPOCHS = 10
BATCH_SIZE = 64


def build_model():
    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def plot_history(history):
    plt.figure(figsize=(10, 4))
    for i, metric in enumerate(["accuracy", "loss"], start=1):
        plt.subplot(1, 2, i)
        plt.plot(history.history[metric], label="train")
        plt.plot(history.history[f"val_{metric}"], label="validation")
        plt.title(metric.title())
        plt.xlabel("Epoch")
        plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)


def main():
    tf.keras.utils.set_random_seed(SEED)

    # Downloaded automatically on the first run
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Normalize pixels to the 0-1 range
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    model = build_model()
    model.summary()

    history = model.fit(x_train, y_train, epochs=EPOCHS,
                        batch_size=BATCH_SIZE, validation_split=0.1)

    _, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    plot_history(history)
    model.save("cifar10_cnn.keras")


if __name__ == "__main__":
    main()
