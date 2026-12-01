import pytest

from galaxyscope.cnn import MorphologyClassifier
from conftest import FakeClip, make_client, png_bytes


def up(data=None, name="g.png", ctype="image/png"):
    return {"file": (name, data if data is not None else png_bytes(), ctype)}


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_info(client):
    j = client.get("/api/info").json()
    assert j["cnn"]["loaded"] is True and j["cnn"]["classes"] == ["elliptical", "spiral", "spiral_barred"]
    assert len(j["clip"]["lens_prompts"]) >= 2 and len(j["clip"]["nonlens_prompts"]) >= 2
    assert "lens" in j["sample_kinds"]


def test_morphology(client):
    r = client.post("/api/morphology", files=up())
    assert r.status_code == 200
    j = r.json()
    assert j["label"] in j["probabilities"]
    assert sum(j["probabilities"].values()) == pytest.approx(1.0, abs=1e-2)


def test_lens(client):
    j = client.post("/api/lens", files=up()).json()
    assert j["score"] == pytest.approx(0.05, abs=1e-4)
    assert j["is_candidate"] is True and len(j["prompts"]) == 6


def test_lens_threshold_applied(cnn):
    with make_client(cnn, lens_threshold=0.1) as c:
        assert c.post("/api/lens", files=up()).json()["is_candidate"] is False


def test_analyze_both(client):
    j = client.post("/api/analyze", files=up()).json()
    assert j["morphology"] and j["lens"] and "errors" not in j
    assert (j["width"], j["height"]) == (80, 60)


def test_analyze_survives_clip_failure(cnn):
    with make_client(cnn, clip=FakeClip(fail=True)) as c:
        j = c.post("/api/analyze", files=up()).json()
    assert j["morphology"] is not None and j["lens"] is None
    assert "unavailable" in j["errors"]["lens"]


def test_clip_off(cnn):
    with make_client(cnn, clip_mode="off") as c:
        assert c.post("/api/lens", files=up()).status_code == 503


def test_missing_weights(tmp_path):
    empty = MorphologyClassifier(tmp_path / "none.pth")
    with make_client(empty) as c:
        assert c.post("/api/morphology", files=up()).status_code == 503
        assert c.get("/api/info").json()["cnn"]["loaded"] is False


def test_rejects_non_image(client):
    r = client.post("/api/analyze", files=up(b"not an image", "x.png"))
    assert r.status_code == 400


def test_rejects_oversize(cnn):
    with make_client(cnn, max_upload_bytes=1024) as c:
        assert c.post("/api/morphology", files=up(png_bytes((400, 400)))).status_code == 413


def test_grayscale_and_rgba_ok(client):
    import io
    from PIL import Image

    for mode in ("L", "RGBA"):
        buf = io.BytesIO(); Image.new(mode, (50, 50)).save(buf, "PNG")
        assert client.post("/api/morphology", files=up(buf.getvalue())).status_code == 200


def test_samples(client):
    r = client.get("/api/sample/spiral?seed=3&size=128")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get("/api/sample/bogus").status_code == 404
    assert client.get("/api/sample/lens?seed=1").content == client.get("/api/sample/lens?seed=1").content
