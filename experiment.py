import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Reproducibility
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# Load Fashion-MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

# Normalize images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Flatten images
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Training and validation data
x_train_final = x_train[:5000]
y_train_final = y_train[:5000]

x_val = x_train[5000:10000]
y_val = y_train[5000:10000]

# Test data
x_test_final = x_test
y_test_final = y_test

# Function to create model
def create_model(reg_type="none"):

    model = keras.Sequential()
    model.add(layers.Input(shape=(784,)))

    if reg_type == "l1":
        reg = regularizers.l1(0.001)
    elif reg_type == "l2":
        reg = regularizers.l2(0.001)
    elif reg_type == "l1_l2":
        reg = regularizers.l1_l2(l1=0.001, l2=0.001)
    else:
        reg = None

    for i in range(4):
        model.add(layers.Dense(256, activation="relu",
                               kernel_regularizer=reg))

        if reg_type == "dropout":
            model.add(layers.Dropout(0.5))

    model.add(layers.Dense(10, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Six experiment configurations
experiments = {
    "No Regularization": "none",
    "L1": "l1",
    "L2": "l2",
    "L1 + L2": "l1_l2",
    "Dropout": "dropout",
    "Early Stopping": "none"
}

results = {}
histories = {}

# Train all models
for name, reg_type in experiments.items():

    print("\nTraining:", name)

    model = create_model(reg_type)

    callbacks = []

    if name == "Early Stopping":
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True
            )
        )

    history = model.fit(
        x_train_final,
        y_train_final,
        validation_data=(x_val, y_val),
        epochs=40,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )

    test_loss, test_accuracy = model.evaluate(
        x_test_final, y_test_final, verbose=0
    )

    train_accuracy = history.history["accuracy"][-1]
    val_accuracy = history.history["val_accuracy"][-1]

    results[name] = {
        "Train Accuracy": train_accuracy,
        "Validation Accuracy": val_accuracy,
        "Test Accuracy": test_accuracy,
        "Accuracy Gap": train_accuracy - val_accuracy
    }

    histories[name] = history

# Display results
print("\n========== FINAL RESULTS ==========")

for name, metrics in results.items():
    print("\n", name)
    for metric, value in metrics.items():
        print(metric, ":", round(value, 4))

# Plot learning curves
plt.figure(figsize=(15, 10))

for i, (name, history) in enumerate(histories.items()):

    plt.subplot(2, 3, i + 1)

    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

    plt.title(name)
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

plt.tight_layout()
plt.show()