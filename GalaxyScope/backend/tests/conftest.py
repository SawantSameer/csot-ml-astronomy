import io
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from galaxyscope.clip_lens import LENS_PROMPTS, NONLENS_PROMPTS, _summarise  # noqa: E402
from galaxyscope.cnn import GalaxyCNN, MorphologyClassifier  # noqa: E402
from galaxyscope.config import Settings  # noqa: E402
from galaxyscope.main import create_app  # noqa: E402


class FakeClip:
    """Stands in for CLIP so tests never touch the network."""

    def __init__(self, fail=False):
        self.fail, self.loaded, self.error = fail, True, None

    def load(self):
        pass

    def score(self, image):
        if self.fail:
            raise OSError("offline")
        return _summarise([0.30] * len(LENS_PROMPTS) + [0.25] * len(NONLENS_PROMPTS))


@pytest.fixture()
def cnn(tmp_path):
    w = tmp_path / "w.pth"
    torch.save(GalaxyCNN(3).state_dict(), w)  # random weights are fine for API plumbing
    return MorphologyClassifier(w)


def make_client(cnn, clip=None, **kw):
    cfg = Settings(frontend_dir=Path("/nonexistent"), **kw)
    return TestClient(create_app(cfg, cnn=cnn, clip=clip or FakeClip()))


@pytest.fixture()
def client(cnn):
    with make_client(cnn) as c:
        yield c


def png_bytes(size=(80, 60), color=(40, 60, 90)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()
