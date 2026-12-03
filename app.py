import streamlit as st
from PIL import Image
from agents.accessibility import analyze_accessibility
from agents.perception import (
    extract_text_from_image,
    detect_ui_components,
    classify_ui_components,
    draw_bounding_boxes,
)
from agents.layout import analyze_layout
from state import findings_to_json

st.set_page_config(page_title="AI Usability Evaluator", page_icon="🔍", layout="wide")
st.title("AI Usability Evaluator")
st.write("Analyze your interface and detect usability problems.")

uploaded_file = st.file_uploader("Upload a screenshot", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Screenshot")
    st.image(image, width="stretch")

    if st.button("Analyze Interface"):
        with st.spinner("Analyzing interface..."):
            text_elements = extract_text_from_image(image)
            candidates = detect_ui_components(image)
            components = classify_ui_components(candidates, text_elements, image)
            layout_results = analyze_layout(components,image)
            accessibility_results = analyze_accessibility(
               image,
               components,
               text_elements
            )
            result_image = draw_bounding_boxes(image, text_elements, components)
            
        st.session_state["result"] = {
            "text_elements": text_elements,
            "components": components,
            "layout_results": layout_results,
            "result_image": result_image,
            "accessibility_results": accessibility_results,
        }

    res = st.session_state.get("result")
    if res:
        text_elements = res["text_elements"]
        components = res["components"]
        layout_results = res["layout_results"]
        accessibility_results = res["accessibility_results"]
        st.success("Analysis completed!")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Detected Components")
            st.image(res["result_image"], width="stretch")
        with col2:
            st.subheader("OCR Analysis")
            if text_elements:
                for item in text_elements:
                    st.write(f"Text: {item['text']}")
            else:
                st.warning("No text detected.")

        st.subheader("UI Components")
        if components:
            for c in components:
                st.write(f"**{c['type']}** — {c.get('text') or 'No text'}")
                st.caption(f"Position: ({c['x']}, {c['y']}) | "
                           f"Size: {c['width']} x {c['height']}")
        else:
            st.warning("No UI components detected.")

        st.subheader("Layout Analysis")
        if len(components) < 2:
            st.warning("Not enough recognized components for layout analysis.")
        elif not layout_results:
            st.success("No layout issues detected.")
        else:
            for f in layout_results:
                st.markdown(f"**{f.id} — {f.claim}** ({f.severity})")
                st.caption(f"{f.status} | confidence {f.confidence}")
                st.write(f"Recommendation: {f.recommendation}")
                st.json(f.evidence)

        st.download_button(
            "Download JSON report",
            findings_to_json(layout_results),
            file_name="report.json",
            mime="application/json",
        )
        st.subheader("Accessibility Analysis")

        if not accessibility_results:
           st.success("No accessibility issues detected.")
        else:
         for f in accessibility_results:
          st.markdown(
            f"**{f.id} — {f.claim}** ({f.severity})"
        )
        st.caption(
            f"{f.status} | confidence {f.confidence}"
        )
        st.write("Recommendation:", f.recommendation)
        st.json(f.evidence)