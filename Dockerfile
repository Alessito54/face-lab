ARG BASE_IMAGE=tensorflow/serving:latest
FROM ${BASE_IMAGE}

COPY reconocimiento-rostro /models/reconocimiento-rostro
ENV MODEL_NAME=reconocimiento-rostro

EXPOSE 8501
