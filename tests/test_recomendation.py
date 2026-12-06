
from agents.recomendation import run, RECO, DEFAULT_RECO


def make_issue(code, severity, confidence=0.8):
    return {
        "code": code,
        "severity": severity,
        "confidence": confidence,
        "recommendation": ""
    }


def test_recommendation_added():
    state = {
        "issues": [
            make_issue("NO_LABEL", "High")
        ]
    }

    result = run(state)

    assert result["issues"][0]["recommendation"] == RECO["NO_LABEL"]


def test_default_recommendation_for_unknown_code():
    state = {
        "issues": [
            make_issue("UNKNOWN_CODE", "Low")
        ]
    }

    result = run(state)

    assert result["issues"][0]["recommendation"] == DEFAULT_RECO


def test_issues_sorted_by_severity():
    state = {
        "issues": [
            make_issue("SPACING", "Low"),
            make_issue("REQ_MARKER", "High"),
            make_issue("BTN_STYLE", "Medium")
        ]
    }

    result = run(state)

    severities = [i["severity"] for i in result["issues"]]

    assert severities == ["High", "Medium", "Low"]


def test_highest_confidence_first_within_same_severity():
    state = {
        "issues": [
            make_issue("NO_LABEL", "High", 0.6),
            make_issue("REQ_MARKER", "High", 0.9)
        ]
    }

    result = run(state)

    confidences = [i["confidence"] for i in result["issues"]]

    assert confidences == [0.9, 0.6]
