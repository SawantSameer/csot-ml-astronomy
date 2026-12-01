"""FastAPI app: REST API under /api, static frontend at /."""
from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from . import __version__
from .clip_lens import LENS_PROMPTS, NONLENS_PROMPTS, ClipLensRanker
from .cnn import MorphologyClassifier
from .config import Settings, get_settings
from .synthetic import KINDS, render_image

log = logging.getLogger("galaxyscope")

COURSE_NOTES = {
    "cnn": "Week 3 CNN: trained for morphology (elliptical / spiral / barred spiral). It was never "
    "taught what a lens is, so its output says nothing about lensing (wrong task, Week 5).",
    "clip": "Week 4 CLIP: zero-shot, no training. Spiral arms and rings can mimic lensed arcs, so "
    "treat high scores as candidates for human review, not discoveries.",
}


def create_app(
    settings: Settings | None = None,
    cnn: MorphologyClassifier | None = None,
    clip: ClipLensRanker | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["cnn"] = cnn or MorphologyClassifier(cfg.weights_path, cfg.meta_path)
        state["clip"] = clip or ClipLensRanker(cfg.clip_model)
        if not state["cnn"].loaded:
            log.warning("CNN weights missing at %s; run `python -m galaxyscope.train`", cfg.weights_path)
        if cfg.clip_mode == "eager":
            try:
                state["clip"].load()
            except Exception as exc:  # keep serving the CNN even if CLIP cannot be fetched
                log.error("CLIP failed to load: %s", exc)
        yield

    app = FastAPI(title="GalaxyScope", version=__version__, lifespan=lifespan)
    if cfg.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(cfg.cors_origins), allow_methods=["*"], allow_headers=["*"])

    async def read_image(upload: UploadFile) -> Image.Image:
        data = await upload.read(cfg.max_upload_bytes + 1)
        if len(data) > cfg.max_upload_bytes:
            raise HTTPException(413, f"Image larger than {cfg.max_upload_bytes // (1024 * 1024)} MB.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, "Could not read that file as an image (use PNG, JPG or WebP).")
        return img.convert("RGB")

    def run_cnn(img: Image.Image) -> dict:
        if not state["cnn"].loaded:
            raise HTTPException(503, "CNN weights are not installed. Run `python -m galaxyscope.train`.")
        return state["cnn"].predict(img)

    def run_clip(img: Image.Image) -> dict:
        if cfg.clip_mode == "off":
            raise HTTPException(503, "Lens ranking is disabled (CLIP_MODE=off).")
        try:
            res = state["clip"].score(img)
        except Exception as exc:
            raise HTTPException(503, f"CLIP is unavailable: {type(exc).__name__}. Check network access to huggingface.co.")
        res["threshold"] = cfg.lens_threshold
        res["is_candidate"] = res["score"] >= cfg.lens_threshold
        return res

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/api/info")
    def info():
        c: MorphologyClassifier = state["cnn"]
        k: ClipLensRanker = state["clip"]
        return {
            "version": __version__,
            "cnn": {"loaded": c.loaded, "classes": c.classes, "card": c.meta},
            "clip": {
                "mode": cfg.clip_mode,
                "model": cfg.clip_model,
                "loaded": k.loaded,
                "error": k.error,
                "threshold": cfg.lens_threshold,
                "lens_prompts": LENS_PROMPTS,
                "nonlens_prompts": NONLENS_PROMPTS,
            },
            "notes": COURSE_NOTES,
            "sample_kinds": list(KINDS),
        }

    @app.post("/api/morphology")
    async def morphology(file: UploadFile = File(...)):
        return run_cnn(await read_image(file))

    @app.post("/api/lens")
    async def lens(file: UploadFile = File(...)):
        return run_clip(await read_image(file))

    @app.post("/api/analyze")
    async def analyze(file: UploadFile = File(...)):
        """Run both models on one cutout. A failure in one model does not hide the other."""
        img = await read_image(file)
        result: dict = {"width": img.width, "height": img.height, "notes": COURSE_NOTES}
        for key, fn in (("morphology", run_cnn), ("lens", run_clip)):
            try:
                result[key] = fn(img)
            except HTTPException as exc:
                result[key] = None
                result.setdefault("errors", {})[key] = exc.detail
        return result

    @app.get("/api/sample/{kind}")
    def sample(kind: str, seed: int = 0, size: int = 256):
        if kind not in KINDS:
            raise HTTPException(404, f"kind must be one of {', '.join(KINDS)}")
        size = max(32, min(size, 512))
        img = render_image(kind, size=64, seed=seed).resize((size, size), Image.BICUBIC)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})

    if cfg.frontend_dir.exists():
        app.mount("/", StaticFiles(directory=cfg.frontend_dir, html=True), name="frontend")
    return app


app = create_app()
