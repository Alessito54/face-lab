"""Entrenamiento del reconocedor de rostros.

Basado en Entrenamiento.py de IABunnies, con estos cambios:
  * --modelo resnet (default): transfer learning con ResNet50V2 (ImageNet).
  * --modelo cnn: la CNN de la diapositiva (2 Conv + MaxPool + Dense 64).
  * Las personas se leen de las carpetas de data/ (orden alfabético = Id).
  * 80% entrenamiento / 20% validación, aumento de datos y EarlyStopping.
  * Se exporta con model.export() (Keras 3); save_model() ya no sirve para TF Serving.

Contrato del modelo (igual para resnet y cnn):
  entrada : float32 [N, 150, 150, 3], RGB, valores 0-255 (el escalado va dentro del modelo)
  salida  : float32 [N, num_personas], probabilidades (softmax)
  Id = argmax(salida); nombre = clases[Id]

Uso:
    python entrenamiento.py
    python entrenamiento.py --modelo cnn --epocas 30
"""
import argparse
import json
import os
import shutil

import numpy as np
import tensorflow as tf
import keras
from keras import layers

TAMANO = 150
MODEL_NAME = 'rostros'          # debe coincidir con el secret MODEL_NAME de GitHub
EXPORT_PATH = f'{MODEL_NAME}/1'  # carpeta que copia el workflow a TF Serving

parser = argparse.ArgumentParser()
parser.add_argument('--modelo', choices=['resnet', 'cnn'], default='resnet')
parser.add_argument('--epocas', type=int, default=20)
parser.add_argument('--data', default='data')
parser.add_argument('--fine-tune', action='store_true',
                    help='(solo resnet) después de entrenar, ajusta también las últimas capas de ResNet')
args = parser.parse_args()

keras.utils.set_random_seed(42)

# ---------- Datos ----------
train_ds, val_ds = keras.utils.image_dataset_from_directory(
    args.data,
    validation_split=0.2,
    subset='both',
    seed=42,
    image_size=(TAMANO, TAMANO),
    batch_size=32,
    label_mode='int',
)
clases = train_ds.class_names
print('Personas (Id -> nombre):', dict(enumerate(clases)))
if len(clases) < 2:
  raise SystemExit('Se necesitan al menos 2 personas en data/')

aumento = keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.15),
    layers.RandomTranslation(0.08, 0.08),
    layers.RandomBrightness(0.2, value_range=(0, 255)),
    layers.RandomContrast(0.2),
], name='aumento')

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(lambda x, y: (aumento(x, training=True), y), num_parallel_calls=AUTOTUNE)
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)


# ---------- Modelos ----------
def modelo_resnet(num_clases):
  entrada = keras.Input(shape=(TAMANO, TAMANO, 3), name='imagen')
  # ResNet50V2 espera valores en [-1, 1]
  x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(entrada)
  base = keras.applications.ResNet50V2(include_top=False, weights='imagenet',
                                       input_shape=(TAMANO, TAMANO, 3))
  base.trainable = False
  x = base(x, training=False)
  x = layers.GlobalAveragePooling2D()(x)
  x = layers.Dropout(0.3)(x)
  salida = layers.Dense(num_clases, activation='softmax', name='persona')(x)
  return keras.Model(entrada, salida, name='rostros_resnet50v2'), base


def modelo_cnn(num_clases):
  # Misma arquitectura que la diapositiva, con escalado incluido y entrada RGB
  model = keras.Sequential([
      keras.Input(shape=(TAMANO, TAMANO, 3), name='imagen'),
      layers.Rescaling(1.0 / 255),
      layers.Conv2D(32, (3, 3), activation='relu'),
      layers.MaxPooling2D((2, 2)),
      layers.Conv2D(64, (3, 3), activation='relu'),
      layers.MaxPooling2D((2, 2)),
      layers.Flatten(),
      layers.Dense(64, activation='relu'),
      layers.Dense(num_clases, activation='softmax', name='persona'),
  ], name='rostros_cnn')
  return model, None


if args.modelo == 'resnet':
  model, base = modelo_resnet(len(clases))
  lr = 1e-3
else:
  model, base = modelo_cnn(len(clases))
  lr = 1e-3

model.compile(optimizer=keras.optimizers.Adam(lr),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

callbacks = [keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5,
                                           restore_best_weights=True)]
model.fit(train_ds, validation_data=val_ds, epochs=args.epocas, callbacks=callbacks)

if args.fine_tune and base is not None:
  print('\n--- Fine-tuning de las últimas capas de ResNet ---')
  base.trainable = True
  for capa in base.layers[:-30]:
    capa.trainable = False
  model.compile(optimizer=keras.optimizers.Adam(1e-5),
                loss='sparse_categorical_crossentropy', metrics=['accuracy'])
  model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=callbacks)

# ---------- Evaluación ----------
loss, acc = model.evaluate(val_ds, verbose=0)
print(f'\nPrecisión en validación (fotos que el modelo NO vio): {acc:.2%}')

y_true, y_pred = [], []
for x, y in val_ds:
  y_true.extend(y.numpy())
  y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
y_true, y_pred = np.array(y_true), np.array(y_pred)
for i, nombre in enumerate(clases):
  m = y_true == i
  if m.any():
    print(f'  {i} {nombre:<15} {np.mean(y_pred[m] == i):.0%} ({m.sum()} fotos)')

# ---------- Exportar ----------
# SavedModel para TF Serving. Se usa tf.saved_model.save con una firma explícita
# (como en el documento del curso): model.export() guarda los pesos dos veces y con
# ResNet el archivo pasa de 100 MB, que es el límite de GitHub.
@tf.function(input_signature=[tf.TensorSpec([None, TAMANO, TAMANO, 3], tf.float32, name='imagen')])
def serve(imagen):
  return {'output_0': model(imagen, training=False)}


shutil.rmtree(EXPORT_PATH, ignore_errors=True)
tf.saved_model.save(model, EXPORT_PATH, signatures={'serving_default': serve})
with open('clases.json', 'w', encoding='utf-8') as f:
  json.dump(clases, f, ensure_ascii=False, indent=2)

# Lista de nombres para la app de Flutter (mismo orden = mismo Id)
dart = os.path.join('app_flutter', 'lib', 'clases.dart')
if os.path.isdir(os.path.dirname(dart)):
  with open(dart, 'w', encoding='utf-8') as f:
    f.write('// Generado por entrenamiento.py: el índice es el Id que regresa el modelo.\n')
    f.write('const List<String> clases = [\n')
    for c in clases:
      f.write(f"  {json.dumps(c, ensure_ascii=False)},\n")
    f.write('];\n')

print(f'\nModelo exportado en {EXPORT_PATH}/ ; clases en clases.json y {dart}')
