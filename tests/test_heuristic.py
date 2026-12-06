
from agents.heuristic import run


def make_input(x=100, y=100, text=""):
    return {
        "type": "input",
        "bbox": [x, y, 200, 40],
        "text": text
    }


def make_text(text, x=100, y=60, w=80, h=20):
    return {
        "text": text,
        "bbox": [x, y, w, h]
    }


def test_required_fields_not_indicated():
    state = {
        "elements": [
            make_input(y=100),
            make_input(y=200)
        ],
        "texts": []
    }

    result = run(state)

    assert any(i["code"] == "REQ_MARKER" for i in result["issues"])


def test_missing_field_label():
    state = {
        "elements": [make_input()],
        "texts": []
    }

    result = run(state)

    assert any(i["code"] == "NO_LABEL" for i in result["issues"])


def test_ambiguous_short_label():
    state = {
        "elements": [make_input()],
        "texts": [
            make_text("Age", x=100, y=60)
        ]
    }

    result = run(state)

    assert any(i["code"] == "AMBIG_LABEL" for i in result["issues"])


def test_repeated_generic_placeholders():
    state = {
        "elements": [
            make_input(text="Enter here"),
            make_input(y=200, text="Enter here")
        ],
        "texts": []
    }

    result = run(state)

    assert any(
        i["code"] == "AMBIG_PLACEHOLDER"
        for i in result["issues"]
    )


def test_no_feedback_visible():
    state = {
        "elements": [],
        "texts": [
            make_text("Username"),
            make_text("Password", y=100)
        ]
    }

    result = run(state)

    assert any(i["code"] == "NO_FEEDBACK" for i in result["issues"])
