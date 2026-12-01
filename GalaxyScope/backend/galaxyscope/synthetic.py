"""Procedural galaxy cutouts.

Used for (a) demo samples in the UI, (b) tests, and (c) a fallback training set when the
Galaxy Zoo 2 images (Kaggle, Week 1) are not available. They are *not* real observations.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

KINDS = ("elliptical", "spiral", "spiral_barred", "lens")


def _grid(size: int):
    ax = np.linspace(-1, 1, size)
    return np.meshgrid(ax, ax)


def _rotate(x, y, ang):
    c, s = np.cos(ang), np.sin(ang)
    return c * x + s * y, -s * x + c * y


def _sersic(r, re, n):
    return np.exp(-(2 * n - 0.324) * ((r / re) ** (1.0 / n) - 1))


def render_array(kind: str, size: int = 64, seed: int | None = None) -> np.ndarray:
    """Return float RGB array in [0, 1] with shape (size, size, 3)."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")
    rng = np.random.default_rng(seed)
    x, y = _grid(size)
    ang = rng.uniform(0, np.pi)
    q = rng.uniform(0.35, 1.0) if kind != "elliptical" else rng.uniform(0.55, 1.0)
    xr, yr = _rotate(x, y, ang)
    r = np.sqrt(xr**2 + (yr / q) ** 2) + 1e-3
    theta = np.arctan2(yr / q, xr)

    if kind in ("elliptical", "lens"):
        lum = _sersic(r, rng.uniform(0.15, 0.3), rng.uniform(2.5, 4.5))
        color = np.array([1.0, 0.82, 0.62]) * rng.uniform(0.9, 1.1)
    else:
        bulge = 1.3 * _sersic(r, rng.uniform(0.06, 0.14), rng.uniform(1.0, 2.0))
        disk = 0.55 * np.exp(-r / rng.uniform(0.28, 0.4))
        m = int(rng.choice([2, 2, 3]))
        pitch = rng.uniform(2.0, 4.0) * rng.choice([-1, 1])
        arms = 1 + rng.uniform(0.5, 0.9) * np.cos(m * (theta - pitch * np.log(r)))
        lum = bulge + disk * arms * (r < 0.85)
        if kind == "spiral_barred":
            length, width = rng.uniform(0.28, 0.42), rng.uniform(0.05, 0.09)
            bar = 1.4 * np.exp(-(xr / length) ** 4 - (yr / (width / max(q, 0.5))) ** 2)
            lum = lum + bar
        color = np.array([0.75, 0.85, 1.0])

    img = lum[..., None] * color
    if kind == "lens":
        # Einstein-ring arc: thin blue segment at the Einstein radius around the lens galaxy.
        r_e = rng.uniform(0.28, 0.5)
        phi0, span = rng.uniform(-np.pi, np.pi), rng.uniform(1.0, 5.5)
        dphi = np.angle(np.exp(1j * (np.arctan2(y, x) - phi0)))
        rr = np.sqrt(x**2 + y**2)
        arc = np.exp(-((rr - r_e) / 0.035) ** 2) * (np.abs(dphi) < span / 2)
        img = img + 0.9 * arc[..., None] * np.array([0.45, 0.65, 1.0])

    img = img / img.max()
    img = img ** rng.uniform(0.5, 0.8)  # stretch, like an asinh display
    img = img + rng.normal(0, rng.uniform(0.01, 0.06), img.shape)  # sky noise
    return np.clip(img, 0, 1).astype(np.float32)


def render_image(kind: str, size: int = 64, seed: int | None = None) -> Image.Image:
    arr = render_array(kind, size=size, seed=seed)
    return Image.fromarray((arr * 255).astype(np.uint8), "RGB")
