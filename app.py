import json
import tempfile
from pathlib import Path

import streamlit as st

from pipeline import run_pipeline

st.set_page_config(page_title="Usability Evaluator", layout="wide")
st.title("Agentic Usability Evaluator")
st.caption("Draft findings require human confirmation; screenshot-only evidence has limitations.")

uploaded = st.file_uploader("Upload a screenshot", type=["png", "jpg", "jpeg"])

# New file uploaded -> forget the previous results
file_key = f"{uploaded.name}-{uploaded.size}" if uploaded else None
if st.session_state.get("file_key") != file_key:
    st.session_state["file_key"] = file_key
    st.session_state.pop("state", None)

if uploaded and st.button("Analyse", type="primary"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.getvalue())
        img_path = Path(tmp.name)
    try:
        with st.spinner("Running agents..."):
            st.session_state["state"] = run_pipeline(str(img_path))
    except Exception as exc:                      
        st.error(f"Analysis failed: {exc}")
    finally:
        img_path.unlink(missing_ok=True)


state = st.session_state.get("state")
if state:
    left, right = st.columns(2)
    left.subheader("Detected elements")
    left.image(state.artifacts["annotated"])

    right.subheader(f"Issues ({len(state.issues)})")
    icons = {"High": "🔴", "Medium": "🟠", "Low": "🟡"}
    for i in state.issues:
        with right.expander(f"{icons.get(i.severity, '⚪')} {i.id} - {i.claim} [{i.severity}]"):
            st.write(f"**Evidence:** {i.evidence}")
            st.write(f"**Recommendation:** {i.recommendation}")
            st.write(f"**Confidence:** {i.confidence}  |  **Agent:** {i.agent}")
    if not state.issues:
        right.info("No issue found by the current checks.")

    st.download_button(
        "Download JSON report",
        json.dumps(state.to_dict(), indent=2, ensure_ascii=False),
        file_name="report.json",
        mime="application/json",
    )