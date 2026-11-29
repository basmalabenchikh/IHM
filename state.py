import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Element:
    kind: str                 # "text" | "input_field" | "button" | "box"
    bbox: tuple               # (x, y, w, h) in pixels
    text: str = ""
    confidence: float = 0.0   # detector confidence (0..1)
    source: str = ""          # "ocr" | "opencv" | "dom"


@dataclass
class Issue:
    id: str                   # U-01, U-02, ...
    category: str             # "accessibility" | "layout" | "heuristic" | "interaction"
    claim: str                # what the problem is
    evidence: str             # what was actually observed/measured
    severity: str             # "High" | "Medium" | "Low"
    recommendation: str
    confidence: str           # "measured" | "possible issue" | "verified"
    agent: str = ""
    bbox: Optional[tuple] = None


@dataclass
class EvalState:
    image_path: str
    url: Optional[str] = None
    out_dir: str = "outputs"
    elements: list = field(default_factory=list)    # list[Element]
    issues: list = field(default_factory=list)      # list[Issue]
    artifacts: dict = field(default_factory=dict)   # e.g. {"annotated": "outputs/annotated.png"}

    def add_issue(self, **kwargs) -> Issue:
        issue = Issue(id=f"U-{len(self.issues) + 1:02d}", **kwargs)
        self.issues.append(issue)
        return issue

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)