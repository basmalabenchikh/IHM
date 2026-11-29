"""Accessibility Agent: measured checks (text contrast, target size)."""
import cv2
import numpy as np

from state import EvalState

MIN_CONTRAST = 4.5     # WCAG AA, normal text
MIN_TARGET = 24        # WCAG 2.2 AA minimum target size (px)


# ------------------------------------------------------------ maths
def _lin(v):
    v /= 255
    return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4


def luminance(rgb):
    r, g, b = (_lin(float(v)) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg, bg):
    l1, l2 = sorted([luminance(fg), luminance(bg)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


# ------------------------------------------------- colour estimation
def estimate_colors(img, bbox):
    """Background = most frequent colour; text = pixels farthest from it.
    Anti-aliasing lightens thin text, so the ratio is an approximation."""
    x, y, w, h = bbox
    crop = img[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1]
    px = crop.reshape(-1, 3).astype(int)
    q = (px // 8) * 8
    vals, counts = np.unique(q, axis=0, return_counts=True)
    bg_bin = vals[counts.argmax()]
    bg = px[(q == bg_bin).all(axis=1)].mean(axis=0)

    dist = np.linalg.norm(px - bg, axis=1)
    k = max(1, int(len(px) * 0.03))
    fg = px[np.argsort(dist)[-k:]].mean(axis=0)

    to_rgb = lambda c: tuple(int(round(v)) for v in c[::-1])   # BGR -> RGB
    return to_rgb(fg), to_rgb(bg)


# ------------------------------------------------------------ checks
def check_contrast(img, state: EvalState):
    for e in state.elements:
        if e.kind != "text" or e.bbox[2] < 8 or e.bbox[3] < 6:
            continue
        fg, bg = estimate_colors(img, e.bbox)
        ratio = contrast_ratio(fg, bg)
        if ratio < MIN_CONTRAST:
            state.add_issue(
                category="accessibility",
                claim="Low text contrast",
                evidence=(
                    f"Text '{e.text}' ~{to_hex(fg)} on ~{to_hex(bg)} = {ratio:.2f}:1 "
                    f"(WCAG AA requires {MIN_CONTRAST}:1). Colours estimated from pixels."
                ),
                severity="Medium" if ratio < 3 else "Low",
                recommendation=f"Darken the text colour to reach at least {MIN_CONTRAST}:1 contrast.",
                confidence="measured",
                agent="accessibility",
                bbox=e.bbox,
            )


def check_target_size(state: EvalState):
    for e in state.elements:
        if e.kind not in ("button", "input_field"):
            continue
        _, _, w, h = e.bbox
        if min(w, h) < MIN_TARGET:
            state.add_issue(
                category="accessibility",
                claim="Interactive target may be too small",
                evidence=(
                    f"{e.kind} '{e.text}' is {w}x{h}px (minimum {MIN_TARGET}x{MIN_TARGET}px). "
                    "Screenshot may be scaled (device pixel ratio), so verify in the DOM."
                ),
                severity="Medium",
                recommendation=f"Enlarge the target to at least {MIN_TARGET}x{MIN_TARGET}px (44px is better).",
                confidence="possible issue",
                agent="accessibility",
                bbox=e.bbox,
            )


# ------------------------------------------------------------ agent
def accessibility_agent(state: EvalState) -> EvalState:
    img = cv2.imread(state.image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {state.image_path}")
    check_contrast(img, state)
    check_target_size(state)
    return state