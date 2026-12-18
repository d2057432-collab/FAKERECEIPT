FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000 \
    HOST=0.0.0.0

# Install Tesseract OCR (so real OCR runs automatically in production) and clean apt cache
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Ensure runtime directories exist and generate demo samples + model if missing
RUN mkdir -p uploads data samples models \
    && python -c "import synthetic_data, pathlib; p = pathlib.Path('samples/manifest.json'); p.is_file() or synthetic_data.generate_samples()" \
    && python -c "import ml_model, pathlib; pathlib.Path('models/receipt_ai.json').is_file() or ml_model.train_model(corpus_size=80, k_folds=5)"

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:' + __import__('os').environ.get('PORT','5000') + '/healthz', timeout=4)"

# Single worker + 4 threads keeps RAM tiny on free tiers and preserves in-memory report cache
CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120"]
