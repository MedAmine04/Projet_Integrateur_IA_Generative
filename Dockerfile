# Image unique pour l'API, le client web, le bot et les outils (la commande change dans docker-compose.yml).
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 ANONYMIZED_TELEMETRY=False
WORKDIR /app
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt
COPY maintidoc ./maintidoc
COPY scripts ./scripts
COPY data/maintenance ./data/maintenance
COPY web_client.py ./
COPY .streamlit ./.streamlit
# utilisateur sans privilège ; artifacts/ (index, base SQLite, photos, secret) est un volume
RUN useradd --create-home --uid 10001 app && mkdir -p /app/artifacts /app/data/pdfs && chown -R app /app/artifacts
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "maintidoc.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
