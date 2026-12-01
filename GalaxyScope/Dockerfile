# GalaxyScope: backend + frontend in one image.   docker build -t galaxyscope . && docker run -p 8000:8000 galaxyscope
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /app

# CPU-only PyTorch keeps the image small (~1 GB instead of ~6 GB).
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt

COPY backend backend
COPY frontend frontend

# Train the demo CNN on procedural galaxies at build time. To ship real weights instead, mount or COPY
# your own galaxy_model.pth + galaxy_model.json into /app/weights (see README) and drop this line.
RUN mkdir -p weights && cd backend && python -m galaxyscope.train --epochs 8

# Optional: bake CLIP into the image so the first lens request is instant (needs huggingface.co at build time).
ARG PRELOAD_CLIP=0
RUN if [ "$PRELOAD_CLIP" = "1" ]; then cd backend && python -c "from galaxyscope.clip_lens import ClipLensRanker; ClipLensRanker('openai/clip-vit-base-patch32').load()"; fi

RUN useradd -m app && chown -R app /app /models 2>/dev/null || true
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1
WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn galaxyscope.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
