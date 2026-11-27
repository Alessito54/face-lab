# Imagen de TF Serving con el modelo "rostros" (para Docker / Kubernetes local).
#  - Linux / Intel / GitHub Actions:  docker build -t rostros:local .
#  - Mac Apple Silicon (M1/M2/M3...): docker build --build-arg BASE_IMAGE=emacski/tensorflow-serving:latest -t rostros:local .
ARG BASE_IMAGE=tensorflow/serving:latest
FROM ${BASE_IMAGE}

# Modelo exportado por entrenamiento.py (./rostros/1)
COPY rostros /models/rostros
ENV MODEL_NAME=rostros

EXPOSE 8501
