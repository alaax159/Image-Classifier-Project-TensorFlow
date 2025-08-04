import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image
import argparse
import json

batch_size = 32
image_size = 224

classNames = {}


def process_image(image):
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, (image_size, image_size))
    image = image / 255
    image = image.numpy()
    return image


def predict(image_path, model_loaded, top_k):
    if top_k <= 0:
        top_k = 1
    image = Image.open(image_path)
    image = np.asarray(image)
    image = process_image(image)
    expImage = np.expand_dims(image, axis=0)
    probes = model_loaded.predict(expImage)
    top_number_values, top_number_indices = tf.nn.top_k(probes, k=top_k)
    top_number_values = top_number_values.numpy()
    top_number_indices = top_number_indices.numpy()
    return top_number_values, top_number_indices, image


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arg1')
    parser.add_argument('arg2')
    parser.add_argument('--top_k')
    parser.add_argument('--category_names', default='label_map.json')
    args = parser.parse_args()

    print(args)

    print('arg1:', args.arg1)
    print('arg2:', args.arg2)
    print('top_k:', args.top_k)
    print('category_names:', args.category_names)

    image_path = args.arg1

    model = tf.keras.models.load_model(args.arg2, custom_objects={'KerasLayer': hub.KerasLayer})

    top_k = args.top_k
    if top_k is None:
        top_k = 5

    with open(args.category_names, 'r') as f:
        classNames = json.load(f)

    probs, classes = predict(image_path, model, int(top_k))

    print(probs)
    print(classes)
