
from agents.layout import run


def make_button(text="Submit", x=10, y=10, color=(0, 100, 200),
                rounded=True, height=40):
    return {
        "type": "button",
        "text": text,
        "bbox": [x, y, 100, height],
        "color": color,
        "rounded": rounded
    }


def make_input(x=10, y=10, height=30):
    return {
        "type": "input",
        "bbox": [x, y, 200, height]
    }


def test_inconsistent_button_style():
    state = {
        "elements": [
            make_button("Submit", color=(0, 100, 200)),
            make_button("Cancel", color=(200, 0, 0))
        ]
    }

    result = run(state)

    assert any(i["code"] == "BTN_STYLE" for i in result["issues"])


def test_consistent_buttons():
    state = {
        "elements": [
            make_button("Submit"),
            make_button("Cancel")
        ]
    }

    result = run(state)

    assert not any(i["code"] == "BTN_STYLE" for i in result["issues"])


def test_inconsistent_button_capitalisation():
    state = {
        "elements": [
            make_button("SUBMIT"),
            make_button("Cancel")
        ]
    }

    result = run(state)

    assert any(i["code"] == "BTN_CASE" for i in result["issues"])


def test_misaligned_fields():
    state = {
        "elements": [
            make_input(x=10, y=10),
            make_input(x=16, y=10)
        ]
    }

    result = run(state)

    assert any(i["code"] == "MISALIGN" for i in result["issues"])


def test_regular_field_alignment():
    state = {
        "elements": [
            make_input(x=10, y=10),
            make_input(x=10, y=60)
        ]
    }

    result = run(state)

    assert not any(i["code"] == "MISALIGN" for i in result["issues"])



def test_irregular_vertical_spacing():
    state = {
        "elements": [
            make_input(x=10, y=10),
            make_input(x=10, y=50),
            make_input(x=10, y=120)
        ]
    }

    result = run(state)

    assert any(i["code"] == "SPACING" for i in result["issues"])


def test_empty_elements():
    state = {"elements": []}

    result = run(state)

    assert result["issues"] == []
