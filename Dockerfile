# SearchGuard API image. The model file is NOT baked in: it is built from ESCI by
#   python -m searchguard.serving.export_model
# and mounted at run time:
#   docker build -t searchguard-api .
#   docker run -p 8000:8000 -v "$(pwd)/artifacts/serving:/app/artifacts/serving:ro" searchguard-api
FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt requirements-serving.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-serving.txt
COPY src/searchguard ./src/searchguard
COPY configs ./configs
# run from source so searchguard.paths resolves /app as the project root (configs/ lives there)
ENV PYTHONPATH=/app/src
RUN useradd --create-home app
USER app
ENV SEARCHGUARD_MODEL=/app/artifacts/serving/tfidf_lr_temperature_v1.joblib
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "searchguard.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
