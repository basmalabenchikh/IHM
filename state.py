from dataclasses import dataclass, asdict
import json


@dataclass
class Finding:
    id: str
    agent: str
    claim: str
    evidence: dict
    severity: str          # High / Medium / Low
    recommendation: str
    confidence: float
    status: str = "possible issue"   # "verified" ila tqaset b pixels

    def to_dict(self):
        return asdict(self)


def findings_to_json(findings, path=None):
    data = [f.to_dict() for f in findings]
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text