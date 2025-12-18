import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

model = tf.keras.models.load_model('fruit_expert_model.h5')

class_names = ['freshapples', 'freshbanana', 'freshoranges', 'rottenapples', 'rottenbanana', 'rottenoranges']

def predict_fruit(img_path):

    img = tf.keras.utils.load_img(img_path, target_size=(150, 150))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = img_array / 255.0
    img_array = tf.expand_dims(img_array, 0) # Создаем батч

    # Делаем предсказание
    predictions = model.predict(img_array)
    score = np.argmax(predictions[0])
    confidence = 100 * np.max(predictions[0])


    print(f"\nРезультат анализа: {class_names[score]}")
    print(f"Уверенность нейросети: {confidence:.2f}%")

    plt.imshow(img)
    plt.title(f"{class_names[score]} ({confidence:.2f}%)")
    plt.axis('off')
    plt.show()


predict_fruit('img_3.png')


