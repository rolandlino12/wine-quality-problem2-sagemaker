
FROM python:3.13.18-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /opt/program

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY train.py .

RUN mkdir -p /opt/ml/model \
    /opt/ml/output/data \
    /opt/ml/input/data/training

ENTRYPOINT ["python", "/opt/program/train.py"]
