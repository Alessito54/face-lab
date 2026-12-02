import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps
import requests

from extraccion.recorte import recortar_cara

SERVER_URL = os.environ.get(
    'SERVER_URL', 'http://localhost:8501/v1/models/reconocimiento-rostro:predict')
# SERVER_URL = os.environ.get(
#     'SERVER_URL', 'https://face-lab-9sdr.onrender.com/v1/models/reconocimiento-rostro:predict')

#image = 'data/Alessandro/rostro_0.jpg'
#image = 'data/Daiana/rostro_0.jpg'
#image = 'data/Dany/rostro_0.jpg'
#image = 'data/Jared/rostro_0.jpg'
image = 'data/Mauricio/rostro_0.jpg'
image = sys.argv[1] if len(sys.argv) > 1 else image

listaPersonas = ['Alessandro', 'Daiana', 'Dany', 'Jared', 'Mauricio']


def main():
  img = recortar_cara(ImageOps.exif_transpose(Image.open(image)).convert('RGB')).convert('L').resize((150, 150))
  img_array = np.asarray(img, dtype='float32') / 255.0

  predict_request = json.dumps({'instances': img_array.reshape(1, 150, 150, 1).tolist()})

  response = requests.post(SERVER_URL, data=predict_request)
  response.raise_for_status()
  prediction = response.json()['predictions'][0]

  print('Imagen:', image)
  print(prediction)
  print(listaPersonas)
  print(np.argmax(prediction))
  print('The predicted class is', listaPersonas[np.argmax(prediction)])
  print('Latency: %.3fs' % response.elapsed.total_seconds())


if __name__ == '__main__':
  main()
