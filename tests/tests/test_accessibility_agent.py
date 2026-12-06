
import agents.accessibility as accessibility


def setup_mock(monkeypatch, contrast_result):
    monkeypatch.setattr(
        accessibility.cv2,
        "imread",
        lambda path: object()
    )
    monkeypatch.setattr(
        accessibility,
        "region_contrast",
        lambda img, bbox, **kwargs: contrast_result
    )


def test_low_text_contrast(monkeypatch):
    setup_mock(monkeypatch, (3.0, (100, 100, 100), (255, 255, 255)))

    state = {
        "image_path": "fake.png",
        "elements": [],
        "texts": [
            {"text": "Username", "bbox": [10, 10, 80, 20]}
        ]
    }

    result = accessibility.run(state)

    assert any(
        issue["code"] == "LOW_CONTRAST"
        for issue in result["issues"]
    )


def test_multiple_low_contrast_texts_are_grouped(monkeypatch):
    setup_mock(monkeypatch, (3.0, (100, 100, 100), (255, 255, 255)))

    state = {
        "image_path": "fake.png",
        "elements": [],
        "texts": [
            {"text": "Username", "bbox": [10, 10, 80, 20]},
            {"text": "Password", "bbox": [10, 50, 80, 20]}
        ]
    }

    result = accessibility.run(state)

    findings = [
        issue for issue in result["issues"]
        if issue["code"] == "LOW_CONTRAST"
    ]

    assert len(findings) == 1
    assert "2 text element(s)" in findings[0]["claim"]


def test_placeholder_low_contrast(monkeypatch):
    setup_mock(monkeypatch, (3.0, (180, 180, 180), (255, 255, 255)))

    state = {
        "image_path": "fake.png",
        "elements": [
            {"type": "input", "bbox": [10, 10, 100, 40]}
        ],
        "texts": []
    }

    result = accessibility.run(state)

    assert any(
        issue["title"] == "Placeholder has low contrast"
        for issue in result["issues"]
    )


def test_small_interactive_target(monkeypatch):
    setup_mock(monkeypatch, None)

    state = {
        "image_path": "fake.png",
        "elements": [
            {"type": "button", "bbox": [10, 10, 20, 30]}
        ],
        "texts": []
    }

    result = accessibility.run(state)

    assert any(
        issue["code"] == "SMALL_TARGET"
        for issue in result["issues"]
    )


def test_no_accessibility_issues(monkeypatch):
    setup_mock(monkeypatch, None)

    state = {
        "image_path": "fake.png",
        "elements": [
            {"type": "button", "bbox": [10, 10, 100, 40]},
            {"type": "input", "bbox": [10, 60, 200, 40]}
        ],
        "texts": [
            {"text": "Username", "bbox": [10, 110, 80, 20]}
        ]
    }

    result = accessibility.run(state)

    assert result["issues"] == []
