"""Recorte de rostro común para captura.py, extraer_video.py y cliente.py.

El cuadro de Haar es muy ajustado (cejas a boca). Se agrega un MARGEN para que
salga la cara completa (frente, barbilla, orejas). La app Flutter
(app_flutter/lib/main.dart) usa el mismo margen: si lo cambias aquí, cámbialo allá
y vuelve a generar el dataset y a entrenar.
"""
import cv2

TAMANO = 150
MARGEN = 0.25  # 25% del lado de la cara en cada dirección

_detector = None


def detector():
  global _detector
  if _detector is None:
    _detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
  return _detector


def detectar(img_bgr, min_lado=80):
  """Regresa la lista de cuadros (x, y, w, h) de caras encontradas."""
  gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
  return detector().detectMultiScale(gris, scaleFactor=1.2, minNeighbors=6,
                                     minSize=(min_lado, min_lado))


def recortar(img_bgr, caja, margen=MARGEN, tamano=TAMANO):
  """Recorte cuadrado centrado en la cara, con margen, redimensionado a tamano x tamano.

  Si el cuadro con margen se sale de la imagen, se recorre hacia dentro; si aun así
  no cabe, se usa el lado más grande posible.
  """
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
