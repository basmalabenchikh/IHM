import statistics
from state import Finding
import numpy as np

def _is_input(c):
    t = c["type"]
    return t.startswith("Input Field") or t == "Password Field" or t == "Dropdown Candidate"


def _is_button(c):
    return c["type"] == "Button"


def _group_rows(controls):
    rows = []
    for c in sorted(controls, key=lambda c: c["y"]):
        center = c["y"] + c["height"] / 2
        for row in rows:
            ref = row[0]
            ref_center = ref["y"] + ref["height"] / 2
            if abs(center - ref_center) <= 0.5 * max(c["height"], ref["height"]):
                row.append(c)
                break
        else:
            rows.append([c])
    return [sorted(r, key=lambda c: c["x"]) for r in rows]


def _group_columns(components, max_distance):
    columns = []
    for c in sorted(components, key=lambda c: c["x"]):
        # compare with the FIRST element, to avoid chaining
        if columns and c["x"] - columns[-1][0]["x"] <= max_distance:
            columns[-1].append(c)
        else:
            columns.append([c])
    return columns

def analyze_layout(components,image=None):
    controls = [c for c in components if _is_input(c) or _is_button(c)]
    findings = []

    def add(claim, evidence, severity, recommendation, confidence=0.7):
        findings.append(Finding(
            id=f"L-{len(findings) + 1:02d}",
            agent="layout",
            claim=claim,
            evidence=evidence,
            severity=severity,
            recommendation=recommendation,
            confidence=confidence,
            status="possible issue",
        ))

    if len(controls) < 2:
        return findings

    unit = statistics.median(c["height"] for c in controls)
    align_tol = 0.3 * unit
    small_gap = 0.2 * unit
    large_gap = 1.5 * unit

    # 1. Column alignment
    inputs = [c for c in controls if _is_input(c)]
    if len(inputs) >= 2:
        for column in _group_columns(inputs, 2 * unit):
            xs = [c["x"] for c in column]
            spread = max(xs) - min(xs)
            if len(column) >= 2 and spread > align_tol:
                add("Fields in the same column are not aligned",
                    {"left_edges": xs, "spread_px": spread,
                     "boxes": [(c["x"], c["y"], c["width"], c["height"]) for c in column]},
                    "Low",
                    "Align the left edges of fields in the same column.",
                    confidence=0.8)

    # 2. Row alignment
    rows = _group_rows(controls)
    for i, row in enumerate(rows, start=1):
        ys = [c["y"] for c in row]
        offset = max(ys) - min(ys)
        if len(row) >= 2 and offset > align_tol:
            add(f"Components in row {i} are not on the same line",
                {"row": i, "offset_px": offset},
                "Low",
                "Align components of the same row on a common baseline.",
                confidence=0.8)

    # 3. Vertical spacing
    gaps = []
    for upper, lower in zip(rows, rows[1:]):
        bottom = max(c["y"] + c["height"] for c in upper)
        top = min(c["y"] for c in lower)
        gaps.append(top - bottom)

    for i, gap in enumerate(gaps, start=1):
        if gap < small_gap:
            add(f"Very small spacing between row {i} and row {i + 1}",
                {"gap_px": gap, "threshold_px": round(small_gap, 1)},
                "Medium",
                "Increase spacing so groups are visually separated.")
        elif gap > large_gap:
            add(f"Large spacing between row {i} and row {i + 1}",
                {"gap_px": gap, "threshold_px": round(large_gap, 1)},
                "Low",
                "Reduce spacing to keep related fields grouped.")

    if len(gaps) >= 2 and max(gaps) - min(gaps) > 0.75 * unit:
        add("Inconsistent vertical spacing between rows",
            {"gaps_px": gaps},
            "Low",
            "Use one consistent spacing value between rows.")

    # 4. Button consistency
        # 4. Button consistency
    buttons = [c for c in controls if _is_button(c)]
    if len(buttons) >= 2:
        heights = [b["height"] for b in buttons]
        if max(heights) - min(heights) > align_tol:
            add("Buttons have different heights",
                {"heights_px": heights},
                "Medium",
                "Use the same height for buttons of the same level.",
                confidence=0.8)

        if image is not None:
            styles = [_button_style(image, b) for b in buttons]
            
            labels = [b["text"] for b in buttons]

            fills = [s["fill_rgb"] for s in styles]
            max_diff = max(
                sum(abs(a - c) for a, c in zip(f1, f2))
                for f1 in fills for f2 in fills
            )
            if max_diff > 80:
                add("Buttons use different colours",
                    {"fill_rgb": fills, "labels": labels},
                    "Medium",
                    "Use a clear primary/secondary hierarchy with consistent styling.",
                    confidence=0.7)

            if len({s["rounded"] for s in styles}) > 1:
                add("Buttons have different corner shapes",
                    {"rounded": [s["rounded"] for s in styles], "labels": labels},
                    "Low",
                    "Use the same corner radius for all buttons.",
                    confidence=0.5)

            if len({s["has_border"] for s in styles}) > 1:
                add("Buttons have inconsistent borders",
                    {"has_border": [s["has_border"] for s in styles],
                     "border_rgb": [s["border_rgb"] for s in styles],
                     "labels": labels},
                    "Low",
                    "Use the same border treatment for buttons of the same level.",
                    confidence=0.6)
    # 5. Overlap
    for i in range(len(controls)):
        for j in range(i + 1, len(controls)):
            a, b = controls[i], controls[j]
            ox = a["x"] < b["x"] + b["width"] and a["x"] + a["width"] > b["x"]
            oy = a["y"] < b["y"] + b["height"] and a["y"] + a["height"] > b["y"]
            if ox and oy:
                add(f"{a['type']} overlaps with {b['type']}",
                    {"a": (a["x"], a["y"], a["width"], a["height"]),
                     "b": (b["x"], b["y"], b["width"], b["height"])},
                    "High",
                    "Separate overlapping components.",
                    confidence=0.6)

    return findings
def _button_style(image, b):
    x, y, w, h = b["x"], b["y"], b["width"], b["height"]
    crop = np.array(image.convert("RGB"))[y:y + h, x:x + w].astype(int)
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return {"fill_rgb": (0, 0, 0), "border_rgb": (0, 0, 0),
                "has_border": False, "rounded": False}

    # fill: a band at 25% height, away from the centred text
    row = crop[int(0.25 * h), int(0.1 * w):int(0.9 * w)]
    fill = np.median(row, axis=0)

    # border: the outermost 2px ring (bbox edge)
    ring = np.concatenate([
        crop[:2].reshape(-1, 3), crop[-2:].reshape(-1, 3),
        crop[:, :2].reshape(-1, 3), crop[:, -2:].reshape(-1, 3),
    ])
    border = np.median(ring, axis=0)

    has_border = bool(np.abs(border - fill).sum() > 45)

    corner = crop[:4, :4].reshape(-1, 3)
    rounded = bool((np.abs(corner - fill).sum(axis=1) > 60).mean() > 0.3)
    return {
        "fill_rgb": tuple(int(v) for v in fill),
        "border_rgb": tuple(int(v) for v in border),
        "has_border": has_border,
        "rounded": rounded,
    }