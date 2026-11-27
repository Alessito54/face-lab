"""Cliente de prueba para TF Serving (como model_client.py del documento del curso).

Uso:
    python cliente.py foto.jpg
    SERVER_URL=https://rostros-service-<namespace>.cloud.okteto.net/v1/models/rostros:predict python cliente.py foto.jpg

Recorta la cara (Haar, igual que captura.py), la reduce a 150x150 RGB y la manda
a TF Serving. Muestra el Id (argmax) y el nombre (clases.json).
"""
import json
import os
import sys

import cv2
import numpy as np
import requests

SERVER_URL = os.environ.get('SERVER_URL', 'http://localhost:8501/v1/models/rostros:predict')
TAMANO = 150


def preparar(ruta):
  img = cv2.imread(ruta)
  if img is None:
    raise SystemExit(f'No se pudo leer {ruta}')
  detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
  caras = detector.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.3, 5)
  if len(caras):
    x, y, w, h = max(caras, key=lambda c: c[2] * c[3])  # la cara más grande
    img = img[y:y + h, x:x + w]
  else:
    print('Aviso: no se detectó cara, se usa la imagen completa')
  img = cv2.resize(img, (TAMANO, TAMANO), interpolation=cv2.INTER_AREA)
  return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # el modelo espera RGB 0-255


def main():
  if len(sys.argv) < 2:
    raise SystemExit('Uso: python cliente.py foto.jpg')
  with open('clases.json', encoding='utf-8') as f:
    clases = json.load(f)

  img = preparar(sys.argv[1])
  peticion = json.dumps({'instances': [img.tolist()]})
  r = requests.post(SERVER_URL, data=peticion, timeout=60)
  r.raise_for_status()
  probs = r.json()['predictions'][0]

  idx = int(np.argmax(probs))
  print('Probabilidades:', {c: round(p, 3) for c, p in zip(clases, probs)})
  print(f'Id: {idx}')
  print(f'Nombre: {clases[idx]}')
  print(f'Confianza: {probs[idx]:.1%}')
  print(f'Latencia: {r.elapsed.total_seconds():.3f}s')


if __name__ == '__main__':
  main()
