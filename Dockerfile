# Tech Challenge FIAP – classificação de tumores de mama
FROM python:3.12-slim-bookworm

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

# libgomp1: dependência em tempo de execução do scikit-learn em imagens slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Compara todos os modelos na validação (usa apenas dados/processados/, sem Kaggle)
CMD ["python", "testeModelagem/06_comparar_todos.py"]