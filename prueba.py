import json

import numpy as np
from PIL import Image
import requests
from numpy import asarray


SERVER_URL = 'http://localhost:8501/v1/models/reconocimiento-rostro:predict'

listaPersonas = ['Alessandro', 'Daiana', 'Dany', 'Jared', 'Mauricio']


def main():
  # img = Image.open('data/Alessandro/rostro_521.jpg')
  img = Image.open('data/Daiana/rostro_0.jpg')
  #img = Image.open('data/Dany/rostro_0.jpg')
  # img = Image.open('data/Jared/rostro_0.jpg')
  # img = Image.open('data/Mauricio/rostro_0.jpg')
  img = img.convert('L')
  img = img.resize((150,150))
  img_array = asarray(img) / 255.0

  img = img_array.reshape(1, 150, 150, 1).tolist()
  predict_request = json.dumps({'instances': img })

  total_time = 0
  num_requests = 1
  for _ in range(num_requests):
    response = requests.post(SERVER_URL, data=predict_request)
    response.raise_for_status()
    total_time += response.elapsed.total_seconds()
    prediction = response.json()['predictions']
    index = int(np.argmax(prediction[0]))

    print(response.json())
    print('Id ', index)
    print(f"This image is {listaPersonas[index]} ({100 * prediction[0][index]:.2f}%).")
    print(f"Latency: {total_time:.3f}s")


if __name__ == '__main__':
  main()
