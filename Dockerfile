# API image. Build with --build-arg WITH_ML=1 to include sentence-transformers and torch (much larger).
FROM python:3.11-slim

ARG WITH_ML=0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip \
 && if [ "$WITH_ML" = "1" ]; then pip install ".[ml]"; else pip install .; fi

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
CMD ["uvicorn", "filings_qa.api:app", "--host", "0.0.0.0", "--port", "8000"]
