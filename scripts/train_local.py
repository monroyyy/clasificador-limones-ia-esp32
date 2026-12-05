import os

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(PROJECT_DIR, "datasets", "train")
MODEL_OUT = os.path.join(PROJECT_DIR, "models", "modelo_clasificador.h5")
REPORT_OUT = os.path.join(PROJECT_DIR, "reports", "reporte_entrenamiento.png")

os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
os.makedirs(os.path.dirname(REPORT_OUT), exist_ok=True)

print("Cargando y dividiendo el conjunto de datos automáticamente...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

class_names = train_dataset.class_names
print(f"Clases detectadas: {class_names}")

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
valid_dataset = valid_dataset.prefetch(buffer_size=AUTOTUNE)

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomContrast(0.1),
])

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    data_augmentation,
    layers.Rescaling(1.0 / 127.5, offset=-1.0),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(len(class_names), activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

print("\nIniciando entrenamiento local...")
history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=EPOCHS,
)

model.save(MODEL_OUT)
print(f"\n¡Entrenamiento completado! Modelo guardado en: {MODEL_OUT}")

acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
epochs_range = range(EPOCHS)

plt.figure(figsize=(8, 8))
plt.plot(epochs_range, acc, label="Precisión de Entrenamiento")
plt.plot(epochs_range, val_acc, label="Precisión de Validación")
plt.legend(loc="lower right")
plt.title("Rendimiento del Clasificador Local")
plt.savefig(REPORT_OUT)
print(f"Gráfica guardada en: {REPORT_OUT}")
