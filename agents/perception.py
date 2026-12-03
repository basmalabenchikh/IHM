import os
import re
import shutil

import cv2
import numpy as np
import pytesseract
from PIL import ImageDraw


def _configure_tesseract():
    env_path = os.environ.get("TESSERACT_CMD")
    if env_path:
        pytesseract.pytesseract.tesseract_cmd = env_path
    elif shutil.which("tesseract") is None:
        win_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(win_path):
            pytesseract.pytesseract.tesseract_cmd = win_path


_configure_tesseract()

OCR_SCALE = 2
MIN_CONF = 20
LOW_CONF = 60


def extract_text_from_image(image):
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, None, fx=OCR_SCALE, fy=OCR_SCALE,
                      interpolation=cv2.INTER_CUBIC)
    results = pytesseract.image_to_data(
        gray, output_type=pytesseract.Output.DICT)

    elements = []
    for i in range(len(results["text"])):
        text = results["text"][i].strip()
        confidence = float(results["conf"][i])
        if not text or confidence < MIN_CONF:
            continue
        elements.append({
            "text": text,
            "x": int(results["left"][i] / OCR_SCALE),
            "y": int(results["top"][i] / OCR_SCALE),
            "width": int(results["width"][i] / OCR_SCALE),
            "height": int(results["height"][i] / OCR_SCALE),
            "confidence": confidence,
            "low_confidence": confidence < LOW_CONF,
        })
    return elements


def _iou(a, b):
    ix = max(0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    iy = max(0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    inter = ix * iy
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union else 0.0


def remove_duplicates(components, threshold=0.7):
    # largest first, so the outer border wins over the inner one
    ordered = sorted(components, key=lambda c: -c["width"] * c["height"])
    filtered = []
    for current in ordered:
        if all(_iou(current, other) < threshold for other in filtered):
            filtered.append(current)
    return filtered


def detect_ui_components(image):
    img_w, img_h = image.size
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 30, 100)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_w, max_w = 0.07 * img_w, 0.75 * img_w
    min_h, max_h = 0.015 * img_w, 0.12 * img_w

    components = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (min_w <= w <= max_w and min_h <= h <= max_h):
            continue
        if not (1.5 <= w / float(h) <= 12):
            continue
        if cv2.contourArea(contour) / float(w * h) < 0.8:
            continue
        components.append({"type": "rectangle_candidate",
                           "x": x, "y": y, "width": w, "height": h})

    components = remove_duplicates(components)
    components.sort(key=lambda c: (c["y"], c["x"]))
    return components


def read_component_text(image, component, margin=3):
    x, y = component["x"] + margin, component["y"] + margin
    w, h = component["width"] - 2 * margin, component["height"] - 2 * margin
    if w <= 0 or h <= 0:
        return ""
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    crop = gray[y:y + h, x:x + w]
    if crop.size == 0:
        return ""
    if crop.mean() < 140:
        crop = 255 - crop
    crop = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, crop = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    return pytesseract.image_to_string(crop, config="--psm 7").strip().lower()


BUTTON_WORDS = ["submit", "cancel", "sign in", "log in", "login", "register",
                "save", "next", "continue", "back", "send", "search"]
SELECT_WORDS = ["choose", "select"]
PLACEHOLDER_PATTERN = r"enter|dd/mm|yyyy|type here|e\.g\."


def _has_word(text, words):
    return any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in words)


def classify_ui_components(components, text_elements, image=None):
    classified = []
    for component in components:
        x, y = component["x"], component["y"]
        w, h = component["width"], component["height"]

        inside_text = []
        for element in text_elements:
            tx, ty = element["x"], element["y"]
            tw, th = element["width"], element["height"]
            ix = max(0, min(x + w, tx + tw) - max(x, tx))
            iy = max(0, min(y + h, ty + th) - max(y, ty))
            text_area = tw * th
            if text_area > 0 and (ix * iy) / text_area >= 0.5:
                inside_text.append(element["text"].lower())

        text = " ".join(inside_text)
        text_source = "page_ocr"
        if not text and image is not None:
            text = read_component_text(image, component)
            text_source = "region_ocr" if text else "none"
        ratio = w / float(h)

        if "password" in text:
            label = "Password Field"
        elif _has_word(text, SELECT_WORDS):
            label = "Dropdown Candidate"
        elif re.search(PLACEHOLDER_PATTERN, text):
            label = "Input Field"
        elif _has_word(text, BUTTON_WORDS):
            label = "Button"
        elif "forgot" in text:
            label = "Link Candidate"
        elif not text and 4 <= ratio <= 12:
            label = "Input Field (empty, candidate)"
        else:
            label = "Unknown"

        new_component = component.copy()
        new_component["type"] = label
        new_component["text"] = text
        new_component["text_source"] = text_source
        new_component["status"] = "candidate"
        classified.append(new_component)
    return classified


TYPE_COLORS = {
    "Button": "green",
    "Input Field": "blue",
    "Password Field": "blue",
    "Dropdown Candidate": "purple",
    "Link Candidate": "teal",
}


def draw_bounding_boxes(image, elements, components=None):
    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)

    for element in elements:
        x, y = element["x"], element["y"]
        w, h = element["width"], element["height"]
        color = "orange" if element.get("low_confidence") else "red"
        draw.rectangle([x, y, x + w, y + h], outline=color, width=1)

    for comp in components or []:
        x, y = comp["x"], comp["y"]
        w, h = comp["width"], comp["height"]
        color = TYPE_COLORS.get(comp["type"].split(" (")[0], "gray")
        draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
        draw.text((x + 2, max(0, y - 12)), comp["type"], fill=color)

    return annotated_image