
import numpy as np

from state import Finding

def _lin(c):
    c = c / 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

def luminance(rgb):
    r, g, b = (_lin(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def contrast_ratio(fg, bg):
    l1, l2 = sorted(
        (luminance(fg), luminance(bg)),
        reverse=True
    )
    return (l1 + 0.05) / (l2 + 0.05)

def sample_text_colors(image, element):
    pixels = np.array(image.convert("RGB"))

    x = int(element["x"])
    y = int(element["y"])
    w = int(element["width"])
    h = int(element["height"])

    height, width, _ = pixels.shape

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)

    if x2 <= x1 or y2 <= y1:
        return None

    # Text region
    text_region = pixels[y1:y2, x1:x2]

    # Surrounding region used to estimate background
    pad = 5

    ex1 = max(0, x1 - pad)
    ey1 = max(0, y1 - pad)
    ex2 = min(width, x2 + pad)
    ey2 = min(height, y2 + pad)

    expanded = pixels[ey1:ey2, ex1:ex2]

    mask = np.ones(expanded.shape[:2], dtype=bool)

    mask[
        y1 - ey1:y2 - ey1,
        x1 - ex1:x2 - ex1
    ] = False

    background_pixels = expanded[mask]

    if len(background_pixels) == 0:
        return None

    bg = np.median(background_pixels, axis=0)

    # Find pixels that differ from the estimated background
    differences = np.linalg.norm(
        text_region.astype(float) - bg,
        axis=2
    )

    foreground_pixels = text_region[differences > 15]

    if len(foreground_pixels) == 0:
        return None

    fg = np.median(foreground_pixels, axis=0)

    return fg, bg

def analyze_accessibility(image, components, text_elements):

    findings = []
    issue_number = 1
    # TEXT CONTRAST CHECK

    low_contrast_texts = []

    for element in text_elements:

        colors = sample_text_colors(image, element)

        if colors is None:
            continue

        fg, bg = colors
        ratio = contrast_ratio(fg, bg)

        if ratio < 4.5:
            low_contrast_texts.append({
                "text": element["text"],
                "contrast_ratio": round(float(ratio), 2),
                "foreground_rgb": [
                    round(float(v)) for v in fg
                ],
                "background_rgb": [
                    round(float(v)) for v in bg
                ]
            })

    if low_contrast_texts:

        findings.append(
            Finding(
                id="A-01",
                agent="accessibility",
                claim="Possible low text contrast",
                evidence={
                    "affected_texts": low_contrast_texts,
                    "number_of_affected_texts": len(
                        low_contrast_texts
                    )
                },
                severity="Medium",
                recommendation=(
                    "Increase the contrast between affected "
                    "text and its background."
                ),
                confidence=0.7,
                status="possible issue"
            )
        )

    issue_number = 2

    # TARGET SIZE CHECK

    for component in components:

        component_type = component.get("type", "")

        interactive = any(
            word in component_type.lower()
            for word in [
                "button",
                "input",
                "password",
                "dropdown",
                "checkbox",
                "link"
            ]
        )

        if not interactive:
            continue

        w = component.get("width", 0)
        h = component.get("height", 0)

        if w < 20 or h < 20:

            findings.append(
                Finding(
                    id=f"A-{issue_number:02d}",
                    agent="accessibility",
                    claim="Possible small interactive target",
                    evidence={
                        "component": component_type,
                        "text": component.get("text"),
                        "width": w,
                        "height": h,
                        "note": (
                            "Measured from screenshot pixels; "
                            "actual clickable area needs verification."
                        )
                    },
                    severity="Low",
                    recommendation=(
                        "Consider increasing the interactive "
                        "target size or its clickable area."
                    ),
                    confidence=0.4,
                    status="possible issue"
                )
            )

            issue_number += 1

    return findings