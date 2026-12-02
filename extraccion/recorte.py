import cv2
import numpy as np
from PIL import Image

TAMANO = 150
MARGEN = 0.25

_detector = None


def detector():
  global _detector
  if _detector is None:
    _detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
  return _detector


def detectar(img_bgr, min_lado=80):
  gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
  return detector().detectMultiScale(gris, scaleFactor=1.2, minNeighbors=6,
                                     minSize=(min_lado, min_lado))


def recortar(img_bgr, caja, margen=MARGEN, tamano=TAMANO):
  x, y, w, h = [int(v) for v in caja]
  alto, ancho = img_bgr.shape[:2]
  lado = int(round(max(w, h) * (1 + 2 * margen)))
  lado = min(lado, ancho, alto)
  cx, cy = x + w / 2, y + h / 2
  x0 = int(round(cx - lado / 2))
  y0 = int(round(cy - lado / 2))
  x0 = max(0, min(x0, ancho - lado))
  y0 = max(0, min(y0, alto - lado))
  cara = img_bgr[y0:y0 + lado, x0:x0 + lado]
  return cv2.resize(cara, (tamano, tamano), interpolation=cv2.INTER_AREA)


def cara_mas_grande(cajas):
  return max(cajas, key=lambda c: c[2] * c[3])


def recortar_cara(img):
  bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
  caras = detectar(bgr, min_lado=max(60, min(bgr.shape[:2]) // 10))
  if len(caras) == 0:
    return img
  return Image.fromarray(cv2.cvtColor(recortar(bgr, cara_mas_grande(caras)), cv2.COLOR_BGR2RGB))
