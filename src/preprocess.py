"""Denoising, illumination correction and local contrast normalisation."""
import cv2
import numpy as np


def denoise(img, ksize):
    """Median filter: removes pixel noise but keeps thin edges fairly sharp."""
    return cv2.medianBlur(img, ksize)


def correct_illumination(img, sigma):
    """Background division: divide by a heavily blurred copy of the image."""
    background = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
    flat = img / (background + 1e-6) * background.mean()
    return np.clip(flat, 0, 255).astype(np.uint8)


def apply_clahe(img, clip, grid):
    """CLAHE with roughly square cells, also on very wide images."""
    height, width = img.shape
    cell = height / grid
    cols = max(1, round(width / cell))
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(cols, grid)).apply(img)


def fabric_columns(img, level):
    """Column range [x0, x1) holding fabric. Only blank sides are trimmed."""
    blank = (img >= level).mean(axis=0) > 0.5
    cols = np.flatnonzero(~blank)
    if cols.size == 0:
        raise ValueError("no fabric found in image")
    return int(cols[0]), int(cols[-1]) + 1


def preprocess(img, cfg):
    """img: 2-D uint8 grayscale image.

    Returns (processed image, valid mask), both the size of the input.
    Anomaly scores must be set to zero where the mask is False.
    """
    x0, x1 = fabric_columns(img, cfg["background_level"])
    part = denoise(img[:, x0:x1], cfg["median_ksize"])
    part = correct_illumination(part, cfg["background_sigma"])
    if cfg.get("use_clahe", True):          # switch for the CLAHE on/off ablation
        part = apply_clahe(part, cfg["clahe_clip"], cfg["clahe_grid"])

    out = np.full(img.shape, int(part.mean()), dtype=np.uint8)
    out[:, x0:x1] = part

    # ignore the fabric edge, but only on sides that were actually trimmed
    left = x0 + cfg["edge_margin"] if x0 > 0 else 0
    right = x1 - cfg["edge_margin"] if x1 < img.shape[1] else img.shape[1]
    mask = np.zeros(img.shape, dtype=bool)
    mask[:, left:right] = True
    return out, mask
