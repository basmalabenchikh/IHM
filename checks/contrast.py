import numpy as np


def _lin(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(rgb):
    r, g, b = (_lin(float(v)) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg, bg):
    l1, l2 = sorted((luminance(fg), luminance(bg)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def region_contrast(img_bgr, bbox, min_diff=15, pad=3):
    """Background is estimated from a ring OUTSIDE the box (anti-aliased
    glyph pixels are blends, so the in-box median is unreliable)."""
    x, y, w, h = [int(v) for v in bbox]
    H, W = img_bgr.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None

    region = img_bgr[y1:y2, x1:x2, ::-1].reshape(-1, 3).astype(float)   # RGB

    ex1, ey1 = max(0, x1 - pad), max(0, y1 - pad)
    ex2, ey2 = min(W, x2 + pad), min(H, y2 + pad)
    expanded = img_bgr[ey1:ey2, ex1:ex2, ::-1].astype(float)
    mask = np.ones(expanded.shape[:2], dtype=bool)
    mask[y1 - ey1:y2 - ey1, x1 - ex1:x2 - ex1] = False
    ring = expanded[mask]
    bg = np.median(ring, axis=0) if len(ring) else np.median(region, axis=0)

    diffs = np.linalg.norm(region - bg, axis=1)
    strong = diffs > min_diff
    if strong.sum() < 6:
        return None

    cutoff = np.percentile(diffs[strong], 80)
    fg = np.median(region[diffs >= cutoff], axis=0)
    ratio = contrast_ratio(fg, bg)
    return float(ratio), [int(round(v)) for v in fg], [int(round(v)) for v in bg]