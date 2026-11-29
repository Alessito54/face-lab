# Servidor ligero para Render (plan gratis 512 MB): modelo ResNet en TFLite.
# Se construye desde la raíz del repo:  docker build -f render/Dockerfile -t rostros-render .
FROM python:3.12-slim

WORKDIR /app
COPY render/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY render/servidor.py rostros.tflite clases.json ./

ENV MODEL_NAME=rostros PYTHONUNBUFFERED=1
EXPOSE 8501
CMD ["python", "servidor.py"]
