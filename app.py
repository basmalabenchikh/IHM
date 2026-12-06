import asyncio
import json
import os
import shutil
import sys
import tempfile
import threading

import cv2
import pytesseract
import streamlit as st

from agents import (perception, layout, accessibility, heuristic,
                    interaction, recomendation, validation)


# ---------------------------------------------------------- Tesseract path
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
    ("Perception", perception),
    ("Layout", layout),
    ("Accessibility", accessibility),
    ("Heuristic", heuristic),
    ("Interaction", interaction),
    ("Recommendation", recomendation),
    ("Validation", validation),
]

SEV_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟡"}
SEV_ORDER = {"High": 0, "Medium": 1, "Low": 2}


# ---------------------------------------------------------------- pipeline
def capture(url, path, width=1000, height=700):
    """Use only on local/demo pages or with permission."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto(url, wait_until="networkidle", timeout=30000)
        page.screenshot(path=path)
        browser.close()


def analyse(image_path, url, out_dir):
    if url:
        capture(url, image_path)

    state = {
        "image_path": image_path,
        "url": url or None,
        "out_dir": out_dir,
        "issues": [],
        "texts": [],
        "elements": [],
    }
    errors = []
    for name, module in PIPELINE:
        try:
            state = module.run(state)
        except Exception as exc:          # one agent must not break the whole run
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    state["errors"] = errors
    return state


def run_in_thread(fn, *args):
    """Playwright (sync API) needs its own thread (Proactor loop on Windows)."""
    box = {}

    def target():
        try:
            if sys.platform == "win32":
                asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
            box["value"] = fn(*args)
        except Exception as exc:
            box["error"] = exc

    t = threading.Thread(target=target)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


# ----------------------------------------------------------------- display
def annotate(state, show_ocr=False):
    img = cv2.imread(state["image_path"])
    if show_ocr:
        for t in state.get("texts", []):
            x, y, w, h = t["bbox"]
            cv2.rectangle(img, (x, y), (x + w, y + h), (160, 160, 160), 1)
    for e in state.get("elements", []):
        x, y, w, h = e["bbox"]
        color = (0, 160, 0) if e["type"] == "button" else (220, 120, 0)   # BGR
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, e["type"], (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    for i in state.get("issues", []):
        if i.get("bbox"):
            x, y, w, h = i["bbox"]
            cv2.rectangle(img, (x - 2, y - 2), (x + w + 2, y + h + 2), (0, 0, 220), 2)
            cv2.putText(img, i.get("id", "?"), (x, y + h + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def get_logs(state):
    for key in ("log", "logs", "trace"):
        if state.get(key):
            return state[key]
    return []


def show_issue(i):
    icon = SEV_ICON.get(i.get("severity"), "⚪")
    title = f"{icon} {i.get('id', '?')} — {i.get('title', i.get('code', ''))}"
    with st.expander(title):
        st.caption(f"{i.get('status', 'possible issue')} | severity {i.get('severity')} | "
                   f"confidence {i.get('confidence')} | agent {i.get('agent', '?')}")
        st.write(f"**Claim:** {i.get('claim', '')}")
        st.write(f"**Evidence:** {i.get('evidence', '')}")
        st.write(f"**Recommendation:** {i.get('recommendation', '')}")
        if i.get("bbox"):
            st.caption(f"bbox (x, y, w, h): {i['bbox']}")


# ---------------------------------------------------------------------- UI
st.set_page_config(page_title="Agentic Usability Evaluator", page_icon="🔍", layout="wide")
st.title("Agentic Usability Evaluator")
st.write("Upload a screenshot, or give a demo/permitted URL to also run the "
         "Interaction agent (DOM labels, empty-submit test).")

mode = st.radio("Input", ["Screenshot", "URL"], horizontal=True)

image_path, url = None, None
workdir = st.session_state.setdefault("workdir", tempfile.mkdtemp(prefix="usab_"))

if mode == "Screenshot":
    up = st.file_uploader("Upload a screenshot", type=["png", "jpg", "jpeg"])
    if up is not None:
        suffix = os.path.splitext(up.name)[1] or ".png"
        image_path = os.path.join(workdir, "input" + suffix)
        with open(image_path, "wb") as fh:
            fh.write(up.getbuffer())
        if st.session_state.get("file_name") != up.name:
            st.session_state["file_name"] = up.name
            st.session_state.pop("state", None)
        st.image(image_path, caption="Uploaded screenshot", width="stretch")
else:
    url = st.text_input("Page URL (local/demo pages or with permission)")
    image_path = os.path.join(workdir, "input.png")

ready = (mode == "Screenshot" and image_path) or (mode == "URL" and url)
if ready and st.button("Analyze Interface"):
    out_dir = os.path.join(workdir, "out")
    os.makedirs(out_dir, exist_ok=True)
    with st.spinner("Running the agents..."):
        try:
            st.session_state["state"] = run_in_thread(analyse, image_path, url, out_dir)
        except Exception as exc:
            st.session_state.pop("state", None)
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")

state = st.session_state.get("state")
if state:
    issues = sorted(state.get("issues", []),
                    key=lambda i: (SEV_ORDER.get(i.get("severity"), 3),
                                   -float(i.get("confidence", 0))))
    st.success("Analysis completed!")
    for err in state.get("errors", []):
        st.warning(f"Agent error — {err}")

    # --- summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Issues", len(issues))
    for col, sev in zip((c2, c3, c4), ("High", "Medium", "Low")):
        col.metric(sev, sum(1 for i in issues if i.get("severity") == sev))

    # --- evidence image + findings
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Evidence image")
        show_ocr = st.checkbox("Show OCR text boxes", value=False)
        st.image(annotate(state, show_ocr), width="stretch")
        after = os.path.join(state.get("out_dir", ""), "after_submit.png")
        if os.path.exists(after):
            st.subheader("After empty submit (Interaction agent)")
            st.image(after, width="stretch")

    with right:
        st.subheader("Findings")
        sev_filter = st.multiselect("Severity", ["High", "Medium", "Low"],
                                    default=["High", "Medium", "Low"])
        only_verified = st.checkbox("Only verified (measured) findings", value=False)
        shown = [i for i in issues
                 if i.get("severity") in sev_filter
                 and (not only_verified or i.get("status") == "verified")]
        if not shown:
            st.info("No findings with these filters.")
        for i in shown:
            show_issue(i)

    # --- OCR text and UI components (always visible)
    st.divider()
    col_ocr, col_ui = st.columns(2)

    with col_ocr:
        st.subheader("OCR Analysis")
        texts = state.get("texts", [])
        if texts:
            for t in texts:
                st.write(f"Text: {t['text']}")
                st.caption(f"confidence {t.get('conf')} | bbox {t['bbox']}")
        else:
            st.warning("No text detected.")

    with col_ui:
        st.subheader("UI Components")
        elements = state.get("elements", [])
        if elements:
            for e in elements:
                st.write(f"**{e['type']}** — {e.get('text') or 'No text'}")
                x, y, w, h = e["bbox"]
                st.caption(f"Position: ({x}, {y}) | Size: {w} x {h}")
        else:
            st.warning("No UI components detected.")

    # --- validation + logs + export
    with st.expander("Validation: dropped findings"):
        dropped = state.get("dropped", [])
        st.write(dropped if dropped else "None")

    with st.expander("Agent log"):
        for line in get_logs(state):
            st.text(line)

    st.download_button(
        "Download JSON report",
        json.dumps({"url": state.get("url"), "issues": issues},
                   indent=2, ensure_ascii=False, default=str),
        file_name="report.json",
        mime="application/json",
    )