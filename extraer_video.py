"""Saca fotos de rostros de un video (o de una carpeta de fotos) para el dataset.

Toma un fotograma cada --cada segundos, detecta la cara con Haar (igual que
captura.py), la recorta a 150x150 y la guarda en data/<Nombre>/. Descarta los
fotogramas casi idénticos al anterior para que haya variedad.

Uso:
    python extraer_video.py Nombre video.mov
    python extraer_video.py Nombre video1.mov video2.mp4 --max 400
    python extraer_video.py Nombre Dataset/Nombre/               # carpeta con fotos (HEIC/JPG/PNG) y videos

Consejos para grabar (con el iPhone, la misma cámara que usa la app):
  * 40-60 s por persona, girando la cabeza despacio a los lados, arriba y abajo,
    cambiando gestos y acercándose/alejándose.
  * Mejor 2 o 3 videos con luz distinta (ventana, luz del cuarto, de lado).
  * Las fotos HEIC del iPhone se convierten solas con `sips` (viene con macOS).
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

import recorte

EXT_IMG = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.heic', '.heif')
EXT_VIDEO = ('.mov', '.mp4', '.m4v', '.avi', '.mkv')

parser = argparse.ArgumentParser()
parser.add_argument('nombre', help='Nombre de la persona (carpeta en data/)')
parser.add_argument('fuentes', nargs='+', help='Videos y/o carpetas con fotos')
parser.add_argument('--cada', type=float, default=0.15, help='Segundos entre fotogramas analizados (default 0.15)')
parser.add_argument('--max', type=int, default=500, help='Máximo de fotos nuevas en total (default 500)')
parser.add_argument('--rotar', type=int, choices=[0, 90, 180, 270], default=0,
                    help='Gira cada imagen/fotograma (grados, sentido horario) si el video viene acostado')
parser.add_argument('--parecido', type=float, default=4.0,
                    help='Diferencia mínima con la foto anterior para guardarla (0 = guardar todas)')
args = parser.parse_args()

carpeta = os.path.join('data', args.nombre)
os.makedirs(carpeta, exist_ok=True)
existentes = [f for f in os.listdir(carpeta) if f.startswith('rostro_') and f.endswith('.jpg')]
siguiente = max([int(f[7:-4]) for f in existentes if f[7:-4].isdigit()], default=-1) + 1

guardadas = 0
ultima = None  # miniatura de la última cara guardada


def procesar(frame):
  """Recorta la cara más grande del fotograma y la guarda si no es repetida."""
  global guardadas, siguiente, ultima
  if args.rotar:
    frame = cv2.rotate(frame, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                               270: cv2.ROTATE_90_COUNTERCLOCKWISE}[args.rotar])
  caras = recorte.detectar(frame, min_lado=max(80, min(frame.shape[:2]) // 8))
  if len(caras) == 0:
    return False
  rostro = recorte.recortar(frame, recorte.cara_mas_grande(caras))  # con margen: cara completa

  mini = cv2.resize(cv2.cvtColor(rostro, cv2.COLOR_BGR2GRAY), (32, 32)).astype('float32')
  if ultima is not None and np.mean(np.abs(mini - ultima)) < args.parecido:
    return False
  ultima = mini

  cv2.imwrite(os.path.join(carpeta, f'rostro_{siguiente}.jpg'), rostro)
  siguiente += 1
  guardadas += 1
  return True


def de_video(ruta):
  cap = cv2.VideoCapture(ruta)  # OpenCV endereza solo los videos verticales del iPhone
  if not cap.isOpened():
    print(f'  No se pudo abrir {ruta}')
    return
  fps = cap.get(cv2.CAP_PROP_FPS) or 30
  total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  salto = max(1, round(fps * args.cada))
  antes = guardadas
  i = 0
  while guardadas < args.max:
    ok = cap.grab()
    if not ok:
      break
    if i % salto == 0:
      ok, frame = cap.retrieve()
      if ok:
        procesar(frame)
    i += 1
  cap.release()
  print(f'  {ruta}: {total} fotogramas ({total / fps:.0f} s) -> {guardadas - antes} caras guardadas')


def leer_imagen(ruta):
  """Lee JPG/PNG con OpenCV; HEIC (iPhone) se convierte antes con sips de macOS."""
  if not ruta.lower().endswith(('.heic', '.heif')):
    return cv2.imread(ruta)
  if not shutil.which('sips'):
    print(f'  No se puede leer HEIC sin sips (macOS): {ruta}')
    return None
  with tempfile.TemporaryDirectory() as tmp:
    salida = os.path.join(tmp, 'foto.jpg')
    # -Z 1600 reduce el tamaño (las fotos del iPhone son enormes y no hace falta)
    r = subprocess.run(['sips', '-s', 'format', 'jpeg', '-Z', '1600', ruta, '--out', salida],
                       capture_output=True)
    return cv2.imread(salida) if r.returncode == 0 else None


def de_carpeta(ruta):
  global ultima
  antes = guardadas
  todos = sorted(os.listdir(ruta))
  # Se ignoran los recortes ya generados (rostro_*.jpg) por si la carpeta es data/<Nombre>
  fotos = [f for f in todos if f.lower().endswith(EXT_IMG) and not f.startswith('rostro_')]
  videos = [f for f in todos if f.lower().endswith(EXT_VIDEO)]
  for f in fotos:
    if guardadas >= args.max:
      break
    img = leer_imagen(os.path.join(ruta, f))
    if img is not None:
      ultima = None  # las fotos son tomas distintas: no se filtran por parecido
      procesar(img)
  print(f'  {ruta}: {len(fotos)} fotos -> {guardadas - antes} caras guardadas')
  for v in videos:
    if guardadas < args.max:
      de_video(os.path.join(ruta, v))


print(f'Guardando en {carpeta} (ya hay {len(existentes)} fotos)')
for fuente in args.fuentes:
  if os.path.isdir(fuente):
    de_carpeta(fuente)
  elif os.path.isfile(fuente):
    de_video(fuente)
  else:
    print(f'  No existe: {fuente}')

print(f'Listo: {guardadas} fotos nuevas de {args.nombre} (total {len(existentes) + guardadas}).')
print('Revisa la carpeta y borra a mano las que no sean de esa persona o salgan borrosas.')
