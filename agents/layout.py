"""Layout Agent: alignment, spacing, label grouping and button consistency.
Works on the Elements produced by the Perception Agent (+ pixel sampling for buttons)."""
import colorsys
from itertools import combinations

import cv2
import numpy as np

from state import EvalState

# ----------------------------------------------------------- thresholds
ALIGN_TOL = 8            # px: left edges closer than this belong to the same column
ALIGN_MIN = 3            # px: offset >= this inside a column is reported
SPACING_MIN_DIFF = 10    # px: minimum difference between row gaps to report
SPACING_RATIO = 0.5      # ... or this fraction of the median gap
LABEL_MAX_GAP = 45       # px: max distance label (above) -> field
LABEL_LEFT_MAX_GAP = 150 # px: max distance label (left) -> field
LABEL_GAP_VARIATION = 8  # px: label->field gaps should be roughly equal
BTN_HEIGHT_TOL = 0.15    # relative height difference between buttons of a row
ROUND_TOL = 0.05         # difference of corner rounding (relative to height)
HUE_TOL = 30             # degrees: two saturated buttons with different hues
SAT_MIN = 0.35
INTERACTIVE = ("input_field", "button")


# --------------------------------------------------------------- helpers
def _union(a, b):
    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])
    return (x1, y1, x2 - x1, y2 - y1)


def _center_inside(inner, outer):
    cx, cy = inner[0] + inner[2] / 2, inner[1] + inner[3] / 2
    return outer[0] <= cx <= outer[0] + outer[2] and outer[1] <= cy <= outer[1] + outer[3]


def _group_rows(elements):
    """Group elements that sit on the same horizontal row."""
    rows = []
    for e in sorted(elements, key=lambda e: e.bbox[1] + e.bbox[3] / 2):
        cy = e.bbox[1] + e.bbox[3] / 2
        if rows:
            row_cy = np.mean([r.bbox[1] + r.bbox[3] / 2 for r in rows[-1]])
            row_h = min(r.bbox[3] for r in rows[-1])
            if abs(cy - row_cy) <= 0.6 * min(e.bbox[3], row_h):
                rows[-1].append(e)
                continue
        rows.append([e])
    return [sorted(r, key=lambda e: e.bbox[0]) for r in rows]


def _labels(state):
    """Text that is NOT inside a field/button (placeholders are not labels)."""
    boxes = [e.bbox for e in state.elements if e.kind in INTERACTIVE]
    return [e for e in state.elements
            if e.kind == "text" and not any(_center_inside(e.bbox, b) for b in boxes)]


# ------------------------------------------------------------ 1. alignment
def check_alignment(state: EvalState):
    items = sorted((e for e in state.elements if e.kind in INTERACTIVE),
                   key=lambda e: e.bbox[0])
    clusters = []
    for e in items:
        if clusters and e.bbox[0] - clusters[-1][-1].bbox[0] <= ALIGN_TOL:
            clusters[-1].append(e)
        else:
            clusters.append([e])

    for cl in clusters:
        xs = [e.bbox[0] for e in cl]
        spread = max(xs) - min(xs)
        if len(cl) < 2 or spread < ALIGN_MIN:
            continue
        med = float(np.median(xs))
        outlier = max(cl, key=lambda e: abs(e.bbox[0] - med))
        state.add_issue(
            category="layout",
            claim="Left edges are almost, but not exactly, aligned",
            evidence=(f"{len(cl)} elements in the same column have left edges between "
                      f"x={min(xs)} and x={max(xs)} ({spread}px apart); "
                      f"'{outlier.text or outlier.kind}' is the outlier."),
            severity="Low",
            recommendation="Align the elements of a column on the same left edge (use a grid or shared container).",
            confidence="possible issue",
            agent="layout",
            bbox=outlier.bbox,
        )


# -------------------------------------------------------------- 2. spacing
def check_spacing(state: EvalState):
    rows = _group_rows([e for e in state.elements if e.kind == "input_field"])
    if len(rows) < 3:      # need at least two gaps to compare
        return
    gaps = []
    for a, b in zip(rows, rows[1:]):
        bottom = max(e.bbox[1] + e.bbox[3] for e in a)
        top = min(e.bbox[1] for e in b)
        gaps.append(top - bottom)
    med = float(np.median(gaps))
    if max(gaps) - min(gaps) > max(SPACING_MIN_DIFF, SPACING_RATIO * abs(med)):
        state.add_issue(
            category="layout",
            claim="Inconsistent vertical spacing between form rows",
            evidence=f"Gaps between consecutive field rows (px): {gaps}.",
            severity="Low",
            recommendation="Use one spacing value between all rows of the same form.",
            confidence="possible issue",
            agent="layout",
        )


# ------------------------------------------------ 3. labels and grouping
def _find_label(field, labels):
    fx, fy, fw, fh = field.bbox
    best = None
    for t in labels:
        tx, ty, tw, th = t.bbox
        gap = fy - (ty + th)
        overlap = min(fx + fw, tx + tw) - max(fx, tx)
        if -2 <= gap <= LABEL_MAX_GAP and overlap >= 0.3 * tw:
            cand = ("above", gap, t)
        else:
            gap_x = fx - (tx + tw)
            cy = ty + th / 2
            if -2 <= gap_x <= LABEL_LEFT_MAX_GAP and fy <= cy <= fy + fh:
                cand = ("left", gap_x, t)
            else:
                continue
        if best is None or cand[1] < best[1]:
            best = cand
    return best


def check_labels(state: EvalState):
    fields = [e for e in state.elements if e.kind == "input_field"]
    labels = _labels(state)
    above_gaps = []

    for f in fields:
        found = _find_label(f, labels)
        if found is None:
            hint = f" (only the placeholder '{f.text}' is visible)" if f.text else ""
            state.add_issue(
                category="layout",
                claim="Field without a nearby visible label",
                evidence=f"No text found above or left of this field within the search distance{hint}.",
                severity="Medium",
                recommendation="Add a persistent label next to the field; placeholders disappear when typing.",
                confidence="possible issue",
                agent="layout",
                bbox=f.bbox,
            )
            continue

        side, gap, lab = found
        if side != "above":
            continue
        above_gaps.append(gap)

        # proximity principle: is the label closer to the field ABOVE than to its own field?
        fx, fw = f.bbox[0], f.bbox[2]
        others = [g for g in fields if g is not f
                  and g.bbox[1] + g.bbox[3] <= lab.bbox[1] + 2
                  and min(fx + fw, g.bbox[0] + g.bbox[2]) - max(fx, g.bbox[0]) >= 0.3 * fw]
        if others:
            gap_above = lab.bbox[1] - max(g.bbox[1] + g.bbox[3] for g in others)
            if gap_above < gap - 2:
                state.add_issue(
                    category="layout",
                    claim="Label may be grouped with the wrong field",
                    evidence=(f"Label '{lab.text}' is {gap_above}px from the field above "
                              f"but {gap}px from its own field."),
                    severity="Medium",
                    recommendation="Reduce the label-to-field gap and increase the gap between form groups.",
                    confidence="possible issue",
                    agent="layout",
                    bbox=lab.bbox,
                )

    if len(above_gaps) >= 2 and max(above_gaps) - min(above_gaps) > LABEL_GAP_VARIATION:
        state.add_issue(
            category="layout",
            claim="Inconsistent label-to-field spacing",
            evidence=f"Label-to-field gaps (px): {above_gaps}.",
            severity="Low",
            recommendation="Use the same distance between every label and its field.",
            confidence="possible issue",
            agent="layout",
        )


# -------------------------------------------- 4. button consistency (pixels)
def _fill_color(img, bbox):
    x, y, w, h = bbox
    region = img[y + int(h * 0.15): y + int(h * 0.85), x + int(w * 0.08): x + int(w * 0.92)]
    if region.size == 0:
        return None
    bgr = np.median(region.reshape(-1, 3), axis=0)     # median ignores the label text
    return tuple(int(v) for v in bgr[::-1])            # RGB


def _corner_inset(img, bbox, fill_rgb):
    """How far we must walk diagonally from each corner before reaching the fill colour.
    ~0 = square corners, large = rounded / pill."""
    x, y, w, h = bbox
    H, W = img.shape[:2]
    fill = np.array(fill_rgb[::-1], dtype=int)
    insets = []
    for cx, cy, dx, dy in [(x, y, 1, 1), (x + w - 1, y, -1, 1),
                           (x, y + h - 1, 1, -1), (x + w - 1, y + h - 1, -1, -1)]:
        d, limit = 0, max(2, h // 2)
        while d < limit:
            px, py = cx + dx * d, cy + dy * d
            if not (0 <= px < W and 0 <= py < H):
                break
            if np.linalg.norm(img[py, px].astype(int) - fill) < 40:
                break
            d += 1
        insets.append(d)
    return float(np.median(insets)) / h


def _hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _shape_name(inset):
    return "square corners" if inset < 0.05 else ("rounded corners" if inset < 0.14 else "pill-shaped")


def check_button_consistency(img, state: EvalState):
    buttons = [e for e in state.elements if e.kind == "button"]
    for row in _group_rows(buttons):
        if len(row) < 2:
            continue
        info = {}
        for b in row:
            fill = _fill_color(img, b.bbox)
            if fill is None:
                continue
            info[id(b)] = (fill, _corner_inset(img, b.bbox, fill))

        for a, b in combinations([r for r in row if id(r) in info], 2):
            (fa, ra), (fb, rb) = info[id(a)], info[id(b)]
            diffs = []

            ha, hb = a.bbox[3], b.bbox[3]
            if abs(ha - hb) > max(4, BTN_HEIGHT_TOL * max(ha, hb)):
                diffs.append(f"different heights ({ha}px vs {hb}px)")
            if abs(ra - rb) > ROUND_TOL:
                diffs.append(f"different shapes ({_shape_name(ra)} vs {_shape_name(rb)})")

            h1, s1, _ = colorsys.rgb_to_hsv(*[v / 255 for v in fa])
            h2, s2, _ = colorsys.rgb_to_hsv(*[v / 255 for v in fb])
            hue_diff = min(abs(h1 - h2), 1 - abs(h1 - h2)) * 360
            if s1 > SAT_MIN and s2 > SAT_MIN and hue_diff > HUE_TOL:
                diffs.append(f"two competing saturated colours ({_hex(fa)} vs {_hex(fb)})")

            if diffs:
                na, nb = a.text or "button", b.text or "button"
                state.add_issue(
                    category="layout",
                    claim="Inconsistent action buttons",
                    evidence=f"'{na}' and '{nb}' (same row) have " + "; ".join(diffs) + ". Measured from pixels.",
                    severity="Medium",
                    recommendation=("Use the same shape and height for both buttons, and express hierarchy "
                                    "with one filled primary button and a neutral/outlined secondary one."),
                    confidence="measured",
                    agent="layout",
                    bbox=_union(a.bbox, b.bbox),
                )


# ------------------------------------------------------------------ agent
def layout_agent(state: EvalState) -> EvalState:
    img = cv2.imread(state.image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {state.image_path}")
    check_alignment(state)
    check_spacing(state)
    check_labels(state)
    check_button_consistency(img, state)
    return state