
import agents.validation as validation


def make_issue(
    code="NO_LABEL",
    title="Missing label",
    bbox=None,
    measured=True,
    recommendation="Add a visible label"
):
    return {
        "code": code,
        "title": title,
        "bbox": bbox,
        "claim": "A usability problem was detected",
        "evidence": "Test evidence",
        "severity": "High",
        "recommendation": recommendation,
        "confidence": 0.8,
        "measured": measured,
        "status": "possible issue",
        "id": ""
    }


def setup_mock(monkeypatch, contrast_result=None):
    monkeypatch.setattr(
        validation.cv2,
        "imread",
        lambda path: object()
    )
    monkeypatch.setattr(
        validation,
        "region_contrast",
        lambda *args, **kwargs: contrast_result
    )


def test_missing_required_field_is_dropped(monkeypatch):
    setup_mock(monkeypatch)

    issue = make_issue()
    issue["claim"] = ""

    state = {
        "image_path": "fake.png",
        "issues": [issue]
    }

    result = validation.run(state)

    assert len(result["issues"]) == 0
    assert result["dropped"][0][1] == "missing required field"


def test_duplicate_issues_are_removed(monkeypatch):
    setup_mock(monkeypatch)

    state = {
        "image_path": "fake.png",
        "issues": [
            make_issue(),
            make_issue()
        ]
    }

    result = validation.run(state)

    assert len(result["issues"]) == 1
    assert result["dropped"][0][1] == "duplicate"


def test_sufficient_contrast_is_dropped(monkeypatch):
    setup_mock(
        monkeypatch,
        (7.0, (0, 0, 0), (255, 255, 255))
    )

    state = {
        "image_path": "fake.png",
        "issues": [
            make_issue(
                code="LOW_CONTRAST",
                title="Insufficient text contrast",
                bbox=[10, 10, 100, 20]
            )
        ]
    }

    result = validation.run(state)

    assert len(result["issues"]) == 0
    assert "contrast is sufficient" in result["dropped"][0][1]


def test_low_contrast_is_verified(monkeypatch):
    setup_mock(
        monkeypatch,
        (3.0, (150, 150, 150), (255, 255, 255))
    )

    state = {
        "image_path": "fake.png",
        "issues": [
            make_issue(
                code="LOW_CONTRAST",
                title="Insufficient text contrast",
                bbox=[10, 10, 100, 20]
            )
        ]
    }

    result = validation.run(state)

    assert len(result["issues"]) == 1
    assert result["issues"][0]["status"] == "verified"


def test_unmeasured_issue_remains_possible(monkeypatch):
    setup_mock(monkeypatch)

    state = {
        "image_path": "fake.png",
        "issues": [
            make_issue(measured=False)
        ]
    }

    result = validation.run(state)

    assert result["issues"][0]["status"] == "possible issue"


def test_unique_ids_are_generated(monkeypatch):
    setup_mock(monkeypatch)

    state = {
        "image_path": "fake.png",
        "issues": [
            make_issue(title="First issue"),
            make_issue(code="BTN_STYLE", title="Second issue")
        ]
    }

    result = validation.run(state)

    ids = [i["id"] for i in result["issues"]]

    assert ids == ["U-01", "U-02"]


def test_measured_feedback_replaces_possible_feedback(monkeypatch):
    setup_mock(monkeypatch)

    state = {
        "image_path": "fake.png",
        "issues": [
            make_issue(
                code="NO_FEEDBACK",
                title="No feedback visible",
                measured=False
            ),
            make_issue(
                code="NO_FEEDBACK",
                title="No feedback verified",
                measured=True
            )
        ]
    }

    result = validation.run(state)

    assert len(result["issues"]) == 1
    assert result["issues"][0]["measured"] is True
