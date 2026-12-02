import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.optimizers import Adam

import numpy as np
from os import listdir
from os.path import join
import cv2
import pandas
import os
import json
import random
import shutil

data = 'data'
print(data)
folders = sorted(
    f for f in os.listdir(data)
    if os.path.isdir(os.path.join(data, f)) and not f.startswith('.')
)
print(folders)

image_names = []
train_labels = []
train_images = []

size = 150,150

for folder in folders:
    for file in os.listdir(os.path.join(data,folder)):
        if file.startswith("rostro_") and file.endswith("jpg"):
            image_names.append(os.path.join(data,folder,file))
            train_labels.append(folder)
            img = cv2.imread(os.path.join(data,folder,file))
            im = cv2.cvtColor(cv2.resize(img,size), cv2.COLOR_BGR2RGB)
            train_images.append(im)
        else:
            continue

train = np.array(train_images)
print(train.shape)

train = train.astype('float32')
label_dummies = pandas.get_dummies(train_labels)
labels =  label_dummies.values.argmax(1)

print(pandas.unique(pandas.Series(train_labels)))
print(pandas.unique(pandas.Series(labels)))

union_list = list(zip(train, labels))
random.shuffle(union_list)
train,labels = zip(*union_list)

train = np.array(train)
labels = np.array(labels)

resnet = keras.applications.ResNet50V2(include_top=False, weights='imagenet', input_shape=(150,150,3))
resnet.trainable = False

model = keras.Sequential([
    keras.Input(shape=(150,150,3)),
    keras.layers.Rescaling(1.0 / 127.5, offset=-1.0),
    resnet,
    keras.layers.GlobalAveragePooling2D(),
    keras.layers.Dense(128, activation=tf.nn.tanh),
    keras.layers.Dense(len(folders), activation=tf.nn.softmax)
])

print(model.summary())
w, b = model.layers[3].get_weights()
print(w.shape)
print(b.shape)

w, b = model.layers[4].get_weights()
print(w.shape)
print(b.shape)

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(train,labels, epochs=10, validation_split=0.2)
w, b = model.layers[3].get_weights()
print(w.shape)
print(w)
print(b.shape)
print(b)

w, b = model.layers[4].get_weights()
print(w.shape)
print(w)
print(b.shape)
print(b)

img_height = 150
img_width = 150

image = cv2.imread('data/Alessandro/rostro_0.jpg')

image_resized = cv2.cvtColor(cv2.resize(image, (img_height, img_width)), cv2.COLOR_BGR2RGB)
image = np.expand_dims(image_resized.astype('float32'), axis=0)

image_pred = model.predict(image)

print(image_pred)
classes_labels = label_dummies.columns.values

image_output_class = classes_labels[np.argmax(image_pred)]
print(classes_labels)
print(np.argmax(image_pred))

print("The predicted class is", image_output_class)

model.save("rostros.keras")
export_path = "./rostros/1"

@tf.function(input_signature=[tf.TensorSpec([None, 150, 150, 3], tf.float32, name='imagen')])
def serve(imagen):
    return {'output_0': model(imagen, training=False)}

funcion = serve.get_concrete_function()
raiz = tf.Module()
raiz._all_variables = list(funcion.variables)
raiz.serve = serve
shutil.rmtree(export_path, ignore_errors=True)
tf.saved_model.save(raiz, export_path, signatures={'serving_default': funcion})

conv = tf.lite.TFLiteConverter.from_saved_model(export_path, signature_keys=['serving_default'])
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_types = [tf.float16]
with open('rostros.tflite', 'wb') as f:
    f.write(conv.convert())

with open('clases.json', 'w', encoding='utf-8') as f:
    json.dump(list(classes_labels), f, ensure_ascii=False, indent=2)
with open('app_flutter/lib/clases.dart', 'w', encoding='utf-8') as f:
    f.write('const List<String> clases = [\n')
    for c in classes_labels:
        f.write(f'  {json.dumps(str(c), ensure_ascii=False)},\n')
    f.write('];\n')
