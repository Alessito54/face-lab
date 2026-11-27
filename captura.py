"""Captura de rostros con la webcam (basado en AlmacenarRostros.py de IABunnies).

Uso:
    python captura.py Nombre            # 300 fotos por defecto
    python captura.py Nombre --fotos 400

Guarda los rostros recortados (150x150, a color) en data/<Nombre>/.
Si la carpeta ya existe, agrega fotos nuevas sin borrar las anteriores.
Teclas: ESC para terminar antes.
"""
import argparse
import os
import time

import cv2

TAMANO = 150  # mismo tamaño que usa entrenamiento.py

parser = argparse.ArgumentParser()
parser.add_argument('nombre', help='Nombre de la persona (será su carpeta y su etiqueta)')
parser.add_argument('--fotos', type=int, default=300)
parser.add_argument('--camara', type=int, default=0)
args = parser.parse_args()

carpeta = os.path.join('data', args.nombre)
os.makedirs(carpeta, exist_ok=True)
inicio = len([f for f in os.listdir(carpeta) if f.endswith('.jpg')])
print(f'Guardando en {carpeta} (ya hay {inicio} fotos)')

for s in range(3, 0, -1):
  print(f'Abriendo cámara en {s}...')
  time.sleep(1)

# En Mac/Linux se usa el backend por defecto (CAP_DSHOW es solo de Windows)
cap = cv2.VideoCapture(args.camara)
if not cap.isOpened():
  raise SystemExit('No se pudo abrir la cámara. En Mac revisa Ajustes > Privacidad > Cámara para la Terminal.')

detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
count = 0
ultimo = 0.0

while count < args.fotos:
  ok, frame = cap.read()
  if not ok:
    break
  frame = cv2.flip(frame, 1)
  gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
  caras = detector.detectMultiScale(gris, scaleFactor=1.3, minNeighbors=5, minSize=(80, 80))

  vista = frame.copy()
  # Una foto cada 0.1 s para que haya variedad (mueve la cabeza, cambia gestos)
  if len(caras) == 1 and time.time() - ultimo > 0.1:
    x, y, w, h = caras[0]
    rostro = cv2.resize(frame[y:y + h, x:x + w], (TAMANO, TAMANO), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(carpeta, f'rostro_{inicio + count}.jpg'), rostro)
    count += 1
    ultimo = time.time()
  for (x, y, w, h) in caras:
    cv2.rectangle(vista, (x, y), (x + w, y + h), (0, 255, 0), 2)
  cv2.putText(vista, f'{args.nombre}: {count}/{args.fotos}', (10, 30),
              cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
  cv2.imshow('Captura de rostros (ESC para salir)', vista)
  if cv2.waitKey(1) == 27:
    break

cap.release()
cv2.destroyAllWindows()
print(f'Se capturaron {count} fotos de {args.nombre}')
