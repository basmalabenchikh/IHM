import cv2
import numpy as np
import pytesseract
import re
from state import log


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / float(aw * ah + bw * bh - inter + 1e-9)


def _nms(boxes, thr=0.4):
    keep = []
    for b in sorted(boxes, key=lambda e: -e["bbox"][2] * e["bbox"][3]):
        if all(_iou(b["bbox"], k["bbox"]) < thr for k in keep):
            keep.append(b)
    return keep


def _seg(seg):
    x1 = min(w[0] for w in seg)
    y1 = min(w[1] for w in seg)
    x2 = max(w[0] + w[2] for w in seg)
    y2 = max(w[1] + w[3] for w in seg)
    return {"text": " ".join(w[4] for w in seg),
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "conf": round(sum(w[5] for w in seg) / len(seg), 1)}


def detect_text(img, scale=2, gap=30):
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    d = pytesseract.image_to_data(cv2.cvtColor(big, cv2.COLOR_BGR2RGB),
                                  output_type=pytesseract.Output.DICT)
    lines = {}
    for i, t in enumerate(d["text"]):
        t = t.strip()
        try:
            conf = float(d["conf"][i])
        except ValueError:
            conf = -1
        if not t or conf < 30 or set(t) <= set("_-|"):
            continue
        k = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        x, y, w, h = [int(d[n][i] / scale) for n in ("left", "top", "width", "height")]
        lines.setdefault(k, []).append((x, y, w, h, t, conf))

    out = []
    for words in lines.values():          # une ligne tesseract peut contenir 2 colonnes
        words.sort()
        seg = [words[0]]
        for w_ in words[1:]:
            if w_[0] - (seg[-1][0] + seg[-1][2]) > gap:
                out.append(_seg(seg))
                seg = []
            seg.append(w_)
        out.append(_seg(seg))
    return out


def detect_inputs(img):
    """Champs = rectangles formes de longues lignes H/V, a fond clair."""
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY_INV)
    hor = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (60, 1)))
    ver = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    box = cv2.dilate(cv2.bitwise_or(hor, ver), np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(box, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w >= 100 and 22 <= h <= 80 and w / h >= 3 and w < 0.7 * W:
            if gray[y + 4:y + h - 4, x + 4:x + w - 4].mean() > 200:   # fond clair
                out.append({"type": "input", "bbox": [x, y, w, h]})
    return _nms(out)



def detect_buttons(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = ((hsv[..., 1] > 90) & (hsv[..., 2] > 50)).astype(np.uint8) * 255

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8)
    )

    cnts, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    out = []

    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)

        if 25 <= h <= 90 and 50 <= w <= 300 and 1.5 <= w / h <= 8:

            # Check how much of the region is filled with color
            roi = mask[y:y+h, x:x+w]
            fill_ratio = cv2.countNonZero(roi) / (w * h)
            # Reject text-only regions
            if fill_ratio < 0.70:
                continue

            corners = [
                mask[y + 1, x + 1],
                mask[y + 1, x + w - 2],
                mask[y + h - 2, x + 1],
                mask[y + h - 2, x + w - 2]
            ]

            rounded = sum(1 for p in corners if p == 0) >= 2

            color = np.median(
                img[y + 3:y + h - 3, x + 3:x + 8].reshape(-1, 3),
                axis=0
            )[::-1]

            out.append({
                "type": "button",
                "bbox": [x, y, w, h],
                "rounded": bool(rounded),
                "color": [int(v) for v in color]
            })

    return out


def _button_text(img, bbox):
    x, y, w, h = bbox
    g = cv2.cvtColor(img[y + 3:y + h - 3, x + 3:x + w - 3], cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return ""
    if g.mean() < 140:
        g = 255 - g                      # texte clair sur fond fonce -> inverser
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return pytesseract.image_to_string(g, config="--psm 7").strip()


def run(state):
    img = cv2.imread(state["image_path"])
    if img is None:
        raise FileNotFoundError(f"Image illisible : {state['image_path']}")

    state["img_size"] = [img.shape[1], img.shape[0]]
    state["texts"] = detect_text(img)
    els = detect_inputs(img) + detect_buttons(img)

    for e in els:
        if e["type"] == "button":
            e["text"] = _button_text(img, e["bbox"])

    for e in els:
        if e["type"] == "input":
            x, y, w, h = e["bbox"]
            inside = [t["text"] for t in state["texts"]
                      if x <= t["bbox"][0] + t["bbox"][2] / 2 <= x + w
                      and y <= t["bbox"][1] + t["bbox"][3] / 2 <= y + h]
            e["text"] = " ".join(inside)

    state["elements"] = sorted(els, key=lambda e: (e["bbox"][1], e["bbox"][0]))
    log(state, f"[perception] {len(state['texts'])} OCR lines, {len(els)} elements")
    return state