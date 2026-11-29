from collections import defaultdict
from pathlib import Path
import os
import shutil

import cv2
import numpy as np
import pytesseract

from state import Element, EvalState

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


def ocr_text(img, scale=2, min_conf=30):
    """Return one Element per text line. OCR is uncertain: we keep the confidence."""
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    data = pytesseract.image_to_data(
        gray, output_type=pytesseract.Output.DICT, config="--psm 11"
    )

    lines = defaultdict(list)
    for i, raw in enumerate(data["text"]):
        text = raw.strip()
        try:
            conf = float(data["conf"][i])
        except ValueError:
            conf = -1
        if not text or conf < min_conf:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines[key].append(i)

    elements = []
    for idx in lines.values():
        idx.sort(key=lambda i: data["left"][i])
        x1 = min(data["left"][i] for i in idx)
        y1 = min(data["top"][i] for i in idx)
        x2 = max(data["left"][i] + data["width"][i] for i in idx)
        y2 = max(data["top"][i] + data["height"][i] for i in idx)
        bbox = (int(x1 / scale), int(y1 / scale), int((x2 - x1) / scale), int((y2 - y1) / scale))
        text = " ".join(data["text"][i].strip() for i in idx)
        conf = float(np.mean([float(data["conf"][i]) for i in idx])) / 100
        elements.append(Element("text", bbox, text, round(conf, 2), "ocr"))
    return elements

def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0


def nms_boxes(boxes, thr=0.6):
    """Remove duplicate boxes (a border produces an inner and an outer contour)."""
    kept = []
    for b in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        if all(iou(b, k) < thr for k in kept):
            kept.append(b)
    return kept


def detect_boxes(img, min_w=40, min_h=18, max_area_ratio=0.15, min_extent=0.85):
    """Find rectangular regions (fields, buttons) with Canny + contours."""
    h_img, w_img = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < min_w or h < min_h:
            continue
        if w * h > max_area_ratio * w_img * h_img:   # ignore page / card / navbar
            continue
        extent = cv2.contourArea(c) / float(w * h)
        if extent < min_extent:                       # letters/words are not rectangles
            continue
        boxes.append((x, y, w, h))
    return nms_boxes(boxes)


def classify_box(img, box):
    """Filled coloured/dark interior -> button. Light interior -> input field."""
    x, y, w, h = box
    pad = max(3, int(min(w, h) * 0.15))
    inner = img[y + pad:y + h - pad, x + pad:x + w - pad]
    if inner.size == 0:
        return "box"
    mean_bgr = inner.reshape(-1, 3).mean(axis=0).astype(np.uint8)
    _, sat, val = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2HSV)[0][0]
    if sat > 80 or val < 120:
        return "button"
    if val > 200 and sat < 40:
        return "input_field"
    return "box"


def attach_text(elements):
    """Give each box the OCR text that lies inside it (button label, placeholder)."""
    texts = [e for e in elements if e.kind == "text"]
    for e in elements:
        if e.kind == "text":
            continue
        x, y, w, h = e.bbox
        inside = [
            t for t in texts
            if x <= t.bbox[0] + t.bbox[2] / 2 <= x + w and y <= t.bbox[1] + t.bbox[3] / 2 <= y + h
        ]
        inside.sort(key=lambda t: t.bbox[0])
        e.text = " ".join(t.text for t in inside)


# ------------------------------------------------------- annotation
COLORS = {  # BGR
    "text": (200, 120, 0),
    "input_field": (0, 160, 0),
    "button": (0, 120, 255),
    "box": (150, 150, 150),
}


def annotate(img, elements, out_path):
    out = img.copy()
    for e in elements:
        x, y, w, h = e.bbox
        color = COLORS.get(e.kind, (150, 150, 150))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 1 if e.kind == "text" else 2)
        if e.kind != "text":
            cv2.putText(out, e.kind, (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)


# ------------------------------------------------------------ agent
def perception_agent(state: EvalState) -> EvalState:
    img = cv2.imread(state.image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {state.image_path}")

    texts = ocr_text(img)
    boxes = [
        Element(classify_box(img, b), b, confidence=0.6, source="opencv")
        for b in detect_boxes(img)
    ]
    state.elements = texts + boxes
    attach_text(state.elements)

    out_path = Path(state.out_dir) / "annotated.png"
    annotate(img, state.elements, out_path)
    state.artifacts["annotated"] = str(out_path)
    return state