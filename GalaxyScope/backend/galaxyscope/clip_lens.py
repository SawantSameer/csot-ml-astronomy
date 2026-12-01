"""Week 4 model: zero-shot strong-lens ranking with a frozen CLIP and a prompt bank."""
from __future__ import annotations

import threading

import torch
import torch.nn.functional as F
from PIL import Image

# Same prompt bank as the Week-4 solution notebook. The non-lens prompts deliberately describe the
# decoys that fool CLIP (spiral arms look like lensed arcs).
LENS_PROMPTS = [
    "a strong gravitational lens with an Einstein ring",
    "a gravitational lens arc next to a galaxy",
    "multiple images of a background source due to gravitational lensing",
]
NONLENS_PROMPTS = [
    "a normal galaxy without gravitational lensing",
    "a spiral galaxy with curved arms but no gravitational lens arc",
    "a smooth elliptical galaxy with no lensing features",
]


class ClipLensRanker:
    """score = mean(similarity to lens prompts) - mean(similarity to non-lens prompts)."""

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._text_emb = None
        self.error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Download/load CLIP once. Thread-safe; records the error instead of crashing the app."""
        with self._lock:
            if self.loaded:
                return
            try:
                from transformers import CLIPModel, CLIPProcessor

                self._model = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()
                self._processor = CLIPProcessor.from_pretrained(self.model_name)
                prompts = LENS_PROMPTS + NONLENS_PROMPTS
                inputs = self._processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
                with torch.no_grad():
                    self._text_emb = F.normalize(self._embed_text(inputs), dim=-1)
                self.error = None
            except Exception as exc:  # network blocked, no HF cache, etc.
                self._model = None
                self.error = f"{type(exc).__name__}: {exc}"
                raise

    # get_*_features returns a tensor in older transformers and an output object in newer ones, so go
    # through the towers + projections directly; that is identical maths and stable across versions.
    def _embed_text(self, inputs) -> torch.Tensor:
        pooled = self._model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).pooler_output
        return self._model.text_projection(pooled)

    def _embed_image(self, inputs) -> torch.Tensor:
        pooled = self._model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
        return self._model.visual_projection(pooled)

    @torch.no_grad()
    def score(self, image: Image.Image) -> dict:
        if not self.loaded:
            self.load()
        inputs = self._processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        emb = F.normalize(self._embed_image(inputs), dim=-1)
        sims = (emb @ self._text_emb.T)[0].cpu().tolist()
        return _summarise(sims)


def _summarise(sims: list[float]) -> dict:
    n = len(LENS_PROMPTS)
    lens_sims, non_sims = sims[:n], sims[n:]
    score = sum(lens_sims) / n - sum(non_sims) / len(non_sims)
    return {
        "score": round(score, 5),
        "lens_similarity": round(sum(lens_sims) / n, 5),
        "nonlens_similarity": round(sum(non_sims) / len(non_sims), 5),
        "prompts": [
            {"text": t, "group": "lens", "similarity": round(s, 5)} for t, s in zip(LENS_PROMPTS, lens_sims)
        ]
        + [{"text": t, "group": "non-lens", "similarity": round(s, 5)} for t, s in zip(NONLENS_PROMPTS, non_sims)],
    }
