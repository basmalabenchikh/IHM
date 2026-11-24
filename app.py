
import streamlit as st
from PIL import Image
from agents.perception import extract_text_from_image

# Page configuration
st.set_page_config(
    page_title="AI Usability Evaluator",
    page_icon="🔍",
    layout="wide"
)

# Application title
st.title("AI Usability Evaluator")

st.write(
    "Upload a screenshot of your website or mobile interface "
    "to analyze its usability."
)

# Upload screenshot
uploaded_file = st.file_uploader(
    "Upload your screenshot",
    type=["png", "jpg", "jpeg"]
)

# If image is uploaded
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Screenshot")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("OCR Analysis")

        if st.button("Analyze Interface"):

            with st.spinner("Extracting text..."):

                elements = extract_text_from_image(image)

            if elements:

                st.success(
                    f"{len(elements)} text elements detected!"
                )

                for element in elements:

                    st.write(
                        f"**Text:** {element['text']}"
                    )

                    st.caption(
                        f"Position: ({element['x']}, {element['y']}) "
                        f"| Confidence: {element['confidence']:.1f}%"
                    )

            else:
                st.warning("No text detected in this screenshot.")

else:
    st.info("Please upload a screenshot to get started.")
