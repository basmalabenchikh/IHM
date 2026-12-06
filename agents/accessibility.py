import cv2

from checks.contrast import region_contrast
from state import make_issue, log

A = "AccessibilityAgent"
MIN_CONTRAST = 4.5
MIN_TARGET = 24


def _center_inside(inner, outer):
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    cx, cy = ix + iw / 2, iy + ih / 2
    return ox <= cx <= ox + ow and oy <= cy <= oy + oh


def run(state):
    img = cv2.imread(state["image_path"])
    new = []
    inputs = [e for e in state["elements"] if e["type"] == "input"]

    # 1) Normal text (OCR) outside input fields -> ONE grouped finding
    hits = []
    for t in state["texts"]:
        if t["bbox"][3] >= 40:                       # skip large headings
            continue
        if any(_center_inside(t["bbox"], e["bbox"]) for e in inputs):
            continue                                  # handled as placeholder below
        r = region_contrast(img, t["bbox"])
        if r and r[0] < MIN_CONTRAST:
            hits.append((r, t))
    if hits:
        worst_r, worst_t = min(hits, key=lambda h: h[0][0])
        listing = "; ".join(f"'{t['text']}' {r[0]:.2f}:1" for r, t in hits)
        new.append(make_issue(
            "LOW_CONTRAST", A, "Insufficient text contrast",
            f"{len(hits)} text element(s) are below the WCAG AA threshold.",
            f"Threshold {MIN_CONTRAST}:1. Measured: {listing}. Worst: "
            f"'{worst_t['text']}' RGB{tuple(worst_r[1])} on RGB{tuple(worst_r[2])}",
            "Medium", 0.85, worst_t["bbox"], measured=True))

    # 2) Placeholders: measure every input by pixels -> ONE grouped finding
    ph = []
    for e in inputs:
        x, y, w, h = e["bbox"]
        r = region_contrast(img, [x + 6, y + 6, w - 12, h - 12], min_diff=8)
        if r and r[0] < MIN_CONTRAST:
            ph.append((r, e))
    if ph:
        worst_r, worst_e = min(ph, key=lambda h: h[0][0])
        listing = "; ".join(f"field at ({e['bbox'][0]},{e['bbox'][1]}) {r[0]:.2f}:1"
                            for r, e in ph)
        new.append(make_issue(
            "LOW_CONTRAST", A, "Placeholder has low contrast",
            f"The text inside {len(ph)} field(s) (placeholder) is very pale.",
            f"Threshold {MIN_CONTRAST}:1. Measured: {listing}. Worst: "
            f"RGB{tuple(worst_r[1])} on RGB{tuple(worst_r[2])}",
            "Medium", 0.8, worst_e["bbox"], measured=True))

    # 3) Target size
    for e in state["elements"]:
        w, h = e["bbox"][2:]
        if min(w, h) < MIN_TARGET:
            new.append(make_issue(
                "SMALL_TARGET", A, "Interactive target too small",
                f"A '{e['type']}' element measures {w}x{h}px (< {MIN_TARGET}px).",
                f"Measured on the screenshot: {w}x{h}px (may differ from CSS px)",
                "Low", 0.5, e["bbox"], measured=True))

    state["issues"] = state.get("issues", []) + new
    log(state, f"[accessibility] {len(new)} issues")
    return state