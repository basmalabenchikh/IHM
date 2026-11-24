
import cv2
import pytesseract
import numpy as np

# Path of Tesseract OCR
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_text_from_image(image):

    # Convert PIL image to NumPy array
    image = np.array(image)

    # Convert RGB to BGR for OpenCV
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Extract text and its coordinates
    results = pytesseract.image_to_data(
        image,
        output_type=pytesseract.Output.DICT
    )

    detected_elements = []

    for i in range(len(results["text"])):

        text = results["text"][i].strip()
        confidence = float(results["conf"][i])

        # Ignore empty text and low-confidence results
        if text and confidence >= 0:

            element = {
                "text": text,
                "x": results["left"][i],
                "y": results["top"][i],
                "width": results["width"][i],
                "height": results["height"][i],
                "confidence": confidence
            }

            detected_elements.append(element)

    return detected_elements
