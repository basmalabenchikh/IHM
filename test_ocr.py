from agents.perception import extract_text

image_path ="data/examples/login.jpg"

elements = extract_text(image_path)

for element in elements:
    print(element)