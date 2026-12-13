import os
import shutil

import pytesseract

from agents import (perception, layout, accessibility, heuristic,
                    interaction, recomendation, validation)


def _configure_tesseract():
    env_path = os.environ.get("TESSERACT_CMD")
    if env_path:
        pytesseract.pytesseract.tesseract_cmd = env_path
    elif shutil.which("tesseract") is None:
        win_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(win_path):
            pytesseract.pytesseract.tesseract_cmd = win_path


_configure_tesseract()

PIPELINE = [
    ("Perception", perception), ("Layout", layout),
    ("Accessibility", accessibility), ("Heuristic", heuristic),
    ("Interaction", interaction), ("Recommendation", recomendation),
    ("Validation", validation),
]


def capture(url, path, width=1000, height=700):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto(url, wait_until="networkidle", timeout=30000)
        page.screenshot(path=path)
        browser.close()


def analyse(image_path, url, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    if url:
        capture(url, image_path)
    state = {"image_path": image_path, "url": url or None, "out_dir": out_dir,
             "issues": [], "texts": [], "elements": []}
    errors = []
    for name, module in PIPELINE:
        try:
            state = module.run(state)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    state["errors"] = errors
    return state