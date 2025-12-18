import tensorflow as tf
from tensorflow.keras import layers, models
import kagglehub
import os
import matplotlib.pyplot as plt

#  ШАГ 1: Автоматическое скачивание датасета
print("Скачивание датасета с Kaggle. Подождите...")
#
path = kagglehub.dataset_download("sriramr/fruits-fresh-and-rotten-for-classification")
print("Путь к файлам датасета:", path)

train_dir = os.path.join(path, "dataset", "train")
test_dir = os.path.join(path, "dataset", "test")

# ШАГ 2: Загрузка картинок в память
IMG_SIZE = (150, 150)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print(f"Обнаружены классы: {class_names}")

#  ШАГ 3: Создание Сверточной нейронной сети (CNN)


model = models.Sequential([
    layers.Rescaling(1. / 255, input_shape=(150, 150, 3)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),  # Регуляризация против переобучения


    layers.Dense(len(class_names), activation='softmax')
])

#  ШАГ 4: Компиляция и Обучение
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nНачинаем обучение...")
history = model.fit(train_ds, validation_data=val_ds, epochs=5)

#  ШАГ 5: Итоговый график
plt.plot(history.history['accuracy'], label='Точность')
plt.plot(history.history['val_accuracy'], label='Валидация')
plt.title('Результат обучения')
plt.legend()
plt.show()


model.save('fruit_expert_model.h5')
print("Модель сохранена как fruit_expert_model.h5")