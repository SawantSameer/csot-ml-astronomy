"""Runtime configuration, all overridable through environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # GalaxyScope/


@dataclass(frozen=True)
class Settings:
    weights_path: Path = Path(os.getenv("GALAXY_WEIGHTS", ROOT / "weights" / "galaxy_model.pth"))
    meta_path: Path = Path(os.getenv("GALAXY_META", ROOT / "weights" / "galaxy_model.json"))
    frontend_dir: Path = Path(os.getenv("FRONTEND_DIR", ROOT / "frontend"))
    clip_model: str = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
    # "lazy" loads CLIP on first lens request, "eager" at startup, "off" disables it.
    clip_mode: str = os.getenv("CLIP_MODE", "lazy")
    # Lens-likeness score = mean(lens prompt sims) - mean(non-lens prompt sims).
    # 0.0 means "closer to the lens prompts than to the decoys"; tune on your own test split.
    lens_threshold: float = float(os.getenv("LENS_THRESHOLD", "0.0"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_MB", "8")) * 1024 * 1024
    cors_origins: tuple[str, ...] = tuple(
        o for o in os.getenv("CORS_ORIGINS", "").split(",") if o
    )


def get_settings() -> Settings:
    return Settings()
