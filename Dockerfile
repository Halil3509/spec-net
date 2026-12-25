FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE CITATION.cff ./
COPY specnet ./specnet

RUN pip install --no-cache-dir .

EXPOSE 8000

CMD ["specnet", "serve", "--host", "0.0.0.0", "--port", "8000"]
