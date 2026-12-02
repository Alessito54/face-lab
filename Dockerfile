ARG BASE_IMAGE=tensorflow/serving:latest
FROM ${BASE_IMAGE}

COPY rostros /models/rostros
ENV MODEL_NAME=rostros

EXPOSE 8501
