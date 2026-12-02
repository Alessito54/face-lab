import argparse
import os
import time

import cv2

import recorte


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

cap = cv2.VideoCapture(args.camara)
if not cap.isOpened():
  raise SystemExit('No se pudo abrir la cámara. En Mac revisa Ajustes > Privacidad > Cámara para la Terminal.')

count = 0
ultimo = 0.0

while count < args.fotos:
  ok, frame = cap.read()
  if not ok:
    break
  frame = cv2.flip(frame, 1)
  caras = recorte.detectar(frame)

  vista = frame.copy()
  if len(caras) == 1 and time.time() - ultimo > 0.1:
    rostro = recorte.recortar(frame, caras[0])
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
