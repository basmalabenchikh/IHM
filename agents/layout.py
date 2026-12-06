import numpy as np

from state import make_issue, log

A = "LayoutAgent"


def _cdist(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def run(state):
    els = state["elements"]
    new = []
    buttons = [e for e in els if e["type"] == "button"]
    inputs = [e for e in els if e["type"] == "input"]

    # 1) Button consistency
    for i in range(len(buttons)):
        for j in range(i + 1, len(buttons)):
            a, b = buttons[i], buttons[j]
            diffs = []
            if a["rounded"] != b["rounded"]:
                diffs.append("shape (rounded vs square corners)")
            if _cdist(a["color"], b["color"]) > 60:
                diffs.append(f"colour RGB{tuple(a['color'])} vs RGB{tuple(b['color'])}")
            if abs(a["bbox"][3] - b["bbox"][3]) > 4:
                diffs.append("height")
            if diffs:
                new.append(make_issue(
                    "BTN_STYLE", A, "Inconsistent action buttons",
                    "Neighbouring buttons do not share a consistent style, so the "
                    "primary/secondary hierarchy is unclear.",
                    f"'{a['text']}' vs '{b['text']}': different " + ", ".join(diffs),
                    "Medium", 0.8, a["bbox"], measured=True))
            ta, tb = a["text"].strip(), b["text"].strip()
            if ta and tb and ta.isupper() != tb.isupper():
                new.append(make_issue(
                    "BTN_CASE", A, "Inconsistent label capitalisation",
                    "Button labels do not use the same letter case.",
                    f"'{ta}' vs '{tb}' (UPPERCASE vs normal case)",
                    "Low", 0.9, b["bbox"], measured=True))

    # 2) Field alignment
    xs = sorted(e["bbox"][0] for e in inputs)
    for u, v in zip(xs, xs[1:]):
        if 2 < v - u < 12:
            new.append(make_issue(
                "MISALIGN", A, "Misaligned fields",
                "Fields in the same column have left edges offset by a few pixels.",
                f"Left edges at x={u}px and x={v}px",
                "Low", 0.7, None, measured=True))
            break

    # 3) Irregular vertical spacing
    rows = sorted({round(e["bbox"][1] / 10) * 10: e for e in inputs}.values(),
                  key=lambda e: e["bbox"][1])
    gaps = [rows[k + 1]["bbox"][1] - (rows[k]["bbox"][1] + rows[k]["bbox"][3])
            for k in range(len(rows) - 1)]
    if len(gaps) >= 2 and min(gaps) > 0 and max(gaps) / min(gaps) > 1.6:
        new.append(make_issue(
            "SPACING", A, "Irregular vertical spacing",
            "The gaps between rows of fields are not constant.",
            f"Measured gaps (px): {gaps}", "Low", 0.7, None, measured=True))

    state["issues"] = state.get("issues", []) + new
    log(state, f"[layout] {len(new)} issues")
    return state