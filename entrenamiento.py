"""Entrenamiento del reconocedor de rostros.

Basado en Entrenamiento.py de IABunnies, con estos cambios:
  * --modelo resnet (default): transfer learning con ResNet50V2 (ImageNet).
  * --modelo cnn: la CNN de la diapositiva (2 Conv + MaxPool + Dense 64).
  * Las personas se leen de las carpetas de data/ (orden alfabético = Id, o --clase0 primero).
  * Solo se usan los recortes data/<Persona>/rostro_*.jpg (los originales se ignoran).
  * 80% entrenamiento / 20% validación, aumento de datos y EarlyStopping.
  * Se exporta con model.export() (Keras 3); save_model() ya no sirve para TF Serving.

Contrato del modelo (igual para resnet y cnn):
  entrada : float32 [N, 150, 150, 3], RGB, valores 0-255 (el escalado va dentro del modelo)
  salida  : float32 [N, num_personas], probabilidades (softmax)
  Id = argmax(salida); nombre = clases[Id]

Uso:
    python entrenamiento.py --clase0 TuNombre     # tú (o tu equipo) = Id 0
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
parser.add_argument('--clase0', default=None,
                    help='Carpeta de data/ que debe ser el Id 0 (el profesor pide que la clase 0 sean ustedes). '
                         'Las demás siguen en orden alfabético.')
parser.add_argument('--fine-tune', action='store_true',
                    help='(solo resnet) después de entrenar, ajusta también las últimas capas de ResNet')
args = parser.parse_args()

keras.utils.set_random_seed(42)

# ---------- Datos ----------
# Orden de las clases = Id. Alfabético, salvo --clase0, que va primero.
carpetas = sorted(d for d in os.listdir(args.data)
                  if os.path.isdir(os.path.join(args.data, d)) and not d.startswith('.'))
if args.clase0:
  if args.clase0 not in carpetas:
    raise SystemExit(f'--clase0 {args.clase0!r} no existe en {args.data}/ (hay: {carpetas})')
  carpetas.remove(args.clase0)
  carpetas.insert(0, args.clase0)

# Solo se usan los recortes rostro_*.jpg: los originales (fotos completas, videos)
# pueden estar en la misma carpeta y NO deben entrar al entrenamiento.
# División 80/20 por persona (estratificada) con semilla fija.
rng = np.random.default_rng(42)
rutas_train, etiq_train, rutas_val, etiq_val = [], [], [], []
for idx, nombre in enumerate(carpetas):
  archivos = sorted(f for f in os.listdir(os.path.join(args.data, nombre))
                    if f.startswith('rostro_') and f.lower().endswith('.jpg'))
  if not archivos:
    raise SystemExit(f'{args.data}/{nombre} no tiene recortes rostro_*.jpg (usa extraer_video.py o captura.py)')
  rutas = [os.path.join(args.data, nombre, f) for f in archivos]
  rng.shuffle(rutas)
  n_val = max(1, round(len(rutas) * 0.2))
  rutas_val += rutas[:n_val]; etiq_val += [idx] * n_val
  rutas_train += rutas[n_val:]; etiq_train += [idx] * (len(rutas) - n_val)
  print(f'  {idx} {nombre:<15} {len(rutas)} fotos ({len(rutas) - n_val} entrenamiento / {n_val} validación)')


def cargar(ruta, etiqueta):
  img = tf.io.decode_jpeg(tf.io.read_file(ruta), channels=3)  # RGB
  img = tf.image.resize(img, (TAMANO, TAMANO))                 # float32 0-255
  return img, etiqueta


def crear_ds(rutas, etiquetas, mezclar):
  ds = tf.data.Dataset.from_tensor_slices((rutas, etiquetas))
  if mezclar:
    ds = ds.shuffle(len(rutas), seed=42, reshuffle_each_iteration=True)
  return ds.map(cargar, num_parallel_calls=tf.data.AUTOTUNE).batch(32)


train_ds = crear_ds(rutas_train, etiq_train, True)
val_ds = crear_ds(rutas_val, etiq_val, False)
clases = carpetas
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
# SavedModel para TF Serving.
#  * model.export() funciona en TF Serving pero guarda los pesos dos veces (180 MB con
#    ResNet, más que el límite de 100 MB de GitHub).
#  * tf.saved_model.save(model) pesa 90 MB, pero TF Serving no encuentra los pesos
#    ("Could not find variable ...").
# Solución: guardar solo la función de predicción y las variables de TensorFlow que usa.
@tf.function(input_signature=[tf.TensorSpec([None, TAMANO, TAMANO, 3], tf.float32, name='imagen')])
def serve(imagen):
  return {'output_0': model(imagen, training=False)}


funcion = serve.get_concrete_function()
raiz = tf.Module()
raiz._all_variables = list(funcion.variables)
raiz.serve = serve
shutil.rmtree(EXPORT_PATH, ignore_errors=True)
tf.saved_model.save(raiz, EXPORT_PATH, signatures={'serving_default': funcion})
model.save(f'{MODEL_NAME}.keras')  # copia completa (fuera de git) para re-exportar sin reentrenar

# TFLite (float16, ~47 MB) para el servidor ligero de Render (render/servidor.py).
# Da las mismas predicciones que el SavedModel (verificado: diferencia < 0.001).
conv = tf.lite.TFLiteConverter.from_saved_model(EXPORT_PATH, signature_keys=['serving_default'])
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_types = [tf.float16]
with open(f'{MODEL_NAME}.tflite', 'wb') as f:
  f.write(conv.convert())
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

print(f'\nModelo exportado en {EXPORT_PATH}/ y {MODEL_NAME}.tflite ; clases en clases.json y {dart}')
