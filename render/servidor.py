import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from ai_edge_litert.interpreter import Interpreter

MODELO = os.environ.get('MODEL_NAME', 'rostros')
RUTA_TFLITE = os.environ.get('MODEL_PATH', 'rostros.tflite')
PUERTO = int(os.environ.get('PORT', '8501'))
MAX_LOTE = 8

interprete = Interpreter(model_path=RUTA_TFLITE, num_threads=1)
ejecutar = interprete.get_signature_runner('serving_default')
candado = threading.Lock()

try:
  with open('clases.json', encoding='utf-8') as f:
    CLASES = json.load(f)
except FileNotFoundError:
  CLASES = []


def predecir(instancias):
  x = np.asarray(instancias, dtype=np.float32)
  if x.ndim != 4 or x.shape[1:] != (150, 150, 3):
    raise ValueError(f'Se esperaba [N,150,150,3] y llegó {list(x.shape)}')
  if x.shape[0] > MAX_LOTE:
    raise ValueError(f'Máximo {MAX_LOTE} imágenes por petición')
  with candado:
    return ejecutar(imagen=x)['output_0'].tolist()


class Manejador(BaseHTTPRequestHandler):
  def _json(self, codigo, datos):
    cuerpo = json.dumps(datos).encode()
    self.send_response(codigo)
    self.send_header('Content-Type', 'application/json')
    self.send_header('Content-Length', str(len(cuerpo)))
    self.end_headers()
    self.wfile.write(cuerpo)

  def do_GET(self):
    if self.path.rstrip('/') == f'/v1/models/{MODELO}':
      self._json(200, {'model_version_status': [
          {'version': '1', 'state': 'AVAILABLE', 'status': {'error_code': 'OK', 'error_message': ''}}]})
    elif self.path == '/':
      self._json(200, {'modelo': MODELO, 'clases': CLASES,
                       'predict': f'/v1/models/{MODELO}:predict'})
    else:
      self._json(404, {'error': 'Ruta no encontrada'})

  def do_POST(self):
    if self.path != f'/v1/models/{MODELO}:predict':
      return self._json(404, {'error': 'Ruta no encontrada'})
    try:
      largo = int(self.headers.get('Content-Length', 0))
      if largo > 10_000_000:
        return self._json(413, {'error': 'Petición demasiado grande'})
      datos = json.loads(self.rfile.read(largo))
      self._json(200, {'predictions': predecir(datos['instances'])})
    except (KeyError, ValueError, TypeError) as e:
      self._json(400, {'error': str(e)})

  def log_message(self, fmt, *args):
    print(f'{self.address_string()} {fmt % args}', flush=True)


if __name__ == '__main__':
  print(f'Modelo {MODELO} ({RUTA_TFLITE}) en el puerto {PUERTO}; clases: {CLASES}', flush=True)
  ThreadingHTTPServer(('0.0.0.0', PUERTO), Manejador).serve_forever()
