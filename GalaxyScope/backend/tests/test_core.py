import json

import numpy as np
import pytest
import torch

from galaxyscope import train
from galaxyscope.clip_lens import LENS_PROMPTS, NONLENS_PROMPTS, _summarise
from galaxyscope.cnn import GalaxyCNN, preprocess
from galaxyscope.synthetic import KINDS, render_array, render_image


@pytest.mark.parametrize("kind", KINDS)
def test_synthetic_valid(kind):
    a = render_array(kind, size=64, seed=1)
    assert a.shape == (64, 64, 3) and a.min() >= 0 and a.max() <= 1
    assert np.array_equal(a, render_array(kind, size=64, seed=1))
    assert not np.array_equal(a, render_array(kind, size=64, seed=2))


def test_synthetic_unknown_kind():
    with pytest.raises(ValueError):
        render_array("quasar")


def test_cnn_shapes():
    x = preprocess(render_image("spiral", seed=0)).unsqueeze(0)
    assert x.shape == (1, 3, 64, 64)
    assert GalaxyCNN(3)(x).shape == (1, 3)


def test_summarise_score():
    n, m = len(LENS_PROMPTS), len(NONLENS_PROMPTS)
    s = _summarise([0.3] * n + [0.2] * m)
    assert s["score"] == pytest.approx(0.1, abs=1e-4)
    assert [p["group"] for p in s["prompts"]].count("lens") == n


def test_training_smoke(tmp_path):
    out = tmp_path / "m.pth"
    meta = train.main(["--epochs", "2", "--per-class", "24", "--out", str(out), "--seed", "0"])
    assert out.exists()
    card = json.loads(out.with_suffix(".json").read_text())
    assert card["classes"] == ["elliptical", "spiral", "spiral_barred"]
    assert meta["n_train"] == 72                                   # 24 per class x 3
    assert np.array(card["confusion_matrix"]).sum() == 60          # test split: max(24//4, 20) x 3
    assert 0 <= card["test_accuracy"] <= 1
    assert torch.load(out, weights_only=True)["classifier.3.weight"].shape[0] == 3


def test_clip_embedding_helpers_return_tensors():
    """Regression: newer transformers return output objects from get_*_features. Use a tiny random CLIP (offline)."""
    from transformers import CLIPConfig, CLIPModel

    from galaxyscope.clip_lens import ClipLensRanker

    cfg = CLIPConfig(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, vocab_size=100, max_position_embeddings=16),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=32, patch_size=16),
        projection_dim=24,
    )
    ranker = ClipLensRanker("tiny")
    ranker._model = CLIPModel(cfg).eval()
    with torch.no_grad():
        t = ranker._embed_text({"input_ids": torch.randint(1, 99, (2, 8)), "attention_mask": torch.ones(2, 8, dtype=torch.long)})
        v = ranker._embed_image({"pixel_values": torch.randn(2, 3, 32, 32)})
    assert t.shape == (2, 24) and v.shape == (2, 24)
