# Hugging Face Spaces image (Docker SDK, free "CPU basic" hardware). Unlike the root Dockerfile, the model
# files are baked in, because a Space has nowhere to mount them. Built by deploy/huggingface/prepare_space.py.
FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
COPY requirements/ ./requirements/
RUN pip install --no-cache-dir -r requirements/base.txt -r requirements/serving.txt \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir transformers
COPY src/searchguard ./src/searchguard
COPY configs ./configs
COPY reports ./reports
COPY artifacts/serving ./artifacts/serving
# Spaces run the container as user 1000
RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app
EXPOSE 7860
CMD ["uvicorn", "searchguard.serving.app:app", "--host", "0.0.0.0", "--port", "7860"]
