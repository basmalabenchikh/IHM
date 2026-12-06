import json
from dataclasses import dataclass, asdict


def make_issue(code, agent, title, claim, evidence, severity, confidence,
               bbox=None, measured=False):
    return {
        "id": "",
        "code": code,
        "agent": agent,
        "title": title,
        "claim": claim,
        "evidence": evidence,
        "severity": severity,            # High / Medium / Low
        "confidence": confidence,
        "bbox": [int(v) for v in bbox] if bbox else None,
        "measured": bool(measured),
        "recommendation": "",
        "status": "possible issue",
    }


def log(state, message):
    state.setdefault("log", []).append(message)
    print(message)


@dataclass
class Finding:                           # ancien schema (compatibilité)
    id: str
    agent: str
    claim: str
    evidence: dict
    severity: str
    recommendation: str
    confidence: float
    status: str = "possible issue"

    def to_dict(self):
        return asdict(self)


def findings_to_json(findings, path=None):
    data = [f.to_dict() if hasattr(f, "to_dict") else f for f in findings]
    text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text