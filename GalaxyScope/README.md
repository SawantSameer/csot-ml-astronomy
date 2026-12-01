# GalaxyScope

An end-to-end web app built from the CSoT'26 **ML in Astronomy** track: upload a galaxy cutout and get

1. **Morphology** (Weeks 1–3): the course's `GalaxyCNN` classifies it as *elliptical / spiral / barred spiral*.
2. **Strong-lens score** (Week 4): a frozen, zero-shot CLIP ranks how lens-like it is, using the course's prompt bank.
3. **Honest framing** (Week 5): the UI reminds you that the CNN is the wrong tool for lensing and that high CLIP scores are *candidates for human review*, not discoveries.

```
GalaxyScope/
├── backend/galaxyscope/   FastAPI app, GalaxyCNN, CLIP ranker, trainer, procedural galaxies
├── backend/tests/         pytest suite (CLIP is faked, no network needed)
├── frontend/              dependency-free HTML/CSS/JS (served by the API at "/")
├── weights/               galaxy_model.pth + galaxy_model.json (model card), git-ignored
├── Dockerfile · docker-compose.yml
```

## Run locally

```bash
cd GalaxyScope/backend
pip install -r requirements-dev.txt
python -m galaxyscope.train --epochs 8      # writes ../weights/galaxy_model.{pth,json}
uvicorn galaxyscope.main:app --port 8000
```

Open <http://localhost:8000>. Interactive API docs are at `/docs`. Run the tests with `python -m pytest`.

## Run with Docker (deployable)

```bash
cd GalaxyScope
docker compose up --build            # http://localhost:8000
# bake CLIP into the image so the first lens request is instant:
docker build --build-arg PRELOAD_CLIP=1 -t galaxyscope .
```

The image trains the demo CNN at build time. It listens on `$PORT`, so it runs unchanged on Cloud Run, Render, Fly.io, Railway and similar hosts.

## Use real data (important)

Out of the box the CNN is trained on **procedurally generated galaxies** so the app works offline and in CI. The UI's model card says so. They are *not* real observations. For real results, train on the Galaxy Zoo 2 `ImageFolder` you built in Week 1:

```bash
python -m galaxyscope.train --data-dir /path/to/galaxy_data --epochs 10
```

To deploy with those weights, put `galaxy_model.pth` and `galaxy_model.json` in `weights/` (remove the training line from the Dockerfile), or point `GALAXY_WEIGHTS` / `GALAXY_META` at them.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/info` | model status, model card (accuracy, confusion matrix, curves), prompts |
| POST | `/api/morphology` | multipart `file` → class + probabilities |
| POST | `/api/lens` | multipart `file` → lens-likeness score, per-prompt similarities, candidate flag |
| POST | `/api/analyze` | both of the above; one model failing does not hide the other |
| GET | `/api/sample/{kind}?seed=&size=` | demo PNG (`elliptical`, `spiral`, `spiral_barred`, `lens`) |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `CLIP_MODE` | `lazy` | `lazy` loads CLIP on first lens request, `eager` at startup, `off` disables |
| `CLIP_MODEL` | `openai/clip-vit-base-patch32` | any Hugging Face CLIP checkpoint |
| `LENS_THRESHOLD` | `0.0` | score cut-off for the "candidate" flag. Calibrate it on your own labelled data (Week 4 uses a precision-favouring percentile) |
| `GALAXY_WEIGHTS` / `GALAXY_META` | `weights/galaxy_model.*` | CNN weights and model card |
| `MAX_UPLOAD_MB` | `8` | upload limit |
| `CORS_ORIGINS` | none | comma-separated origins, only needed if the frontend is hosted separately |

## Known limits

- CLIP needs `huggingface.co` the first time (about 600 MB). If it is unreachable, the lens panel reports that and the CNN keeps working.
- The lens score is an uncalibrated ranking signal. Spiral arms and rings can score high, and strong lenses are rare, so accuracy is the wrong metric.
- The Week-5 VLM audit (Qwen2-VL) needs a GPU and is deliberately not part of the web service.
