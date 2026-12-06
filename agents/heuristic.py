import re

from state import make_issue, log

A = "HeuristicAgent"
GENERIC = {"enter here", "choose", "type here", "..."}

# Meta text of the demo image (red note under the form): excluded, otherwise
# words like "required" or "progress" hide real issues.
_DEMO_NOTE = re.compile(r"not clearly indicated|no visible", re.I)


def _label_for(inp, texts):
    """Label = text just above (<=45px) or to the left of the field."""
    x, y, w, h = inp["bbox"]
    for t in texts:
        tx, ty, tw, th = t["bbox"]
        above = -10 <= y - (ty + th) <= 45 and abs(tx - x) <= 40
        left = (tx + tw <= x and 0 <= x - (tx + tw) <= 150
                and abs((ty + th / 2) - (y + h / 2)) < h)
        if above or left:
            return t
    return None


def run(state):
    texts = [t for t in state["texts"] if not _DEMO_NOTE.search(t["text"])]
    els = state["elements"]
    inputs = [e for e in els if e["type"] == "input"]
    alltext = " ".join(t["text"].lower() for t in texts)
    new = []

    # Required fields not indicated
    if len(inputs) >= 2 and "*" not in alltext and not re.search(
            r"\b(required|optional)\b", alltext):
        new.append(make_issue(
            "REQ_MARKER", A, "Required fields not indicated",
            "Nothing shows which fields are required.",
            "No '*' or required/optional wording in the OCR text",
            "High", 0.7))

    # Missing / ambiguous labels
    for inp in inputs:
        others = [t for t in texts if t["text"] != inp.get("text")]
        lab = _label_for(inp, others)
        if lab is None:
            new.append(make_issue(
                "NO_LABEL", A, "Field without a visible label",
                "A field has no visible associated label.",
                "No OCR text just above or to the left of the field",
                "High", 0.6, inp["bbox"]))
        elif len(lab["text"].split()) == 1 and len(lab["text"]) <= 5:
            new.append(make_issue(
                "AMBIG_LABEL", A, "Potentially ambiguous label",
                f"The label '{lab['text']}' is very short and may be ambiguous "
                "out of context.",
                f"OCR label = '{lab['text']}'", "Low", 0.4, inp["bbox"]))

    # Repeated generic placeholders
    ph = [e["text"].strip().lower() for e in inputs if e.get("text", "").strip()]
    dup = {p for p in ph if ph.count(p) > 1 and p in GENERIC}
    if dup:
        new.append(make_issue(
            "AMBIG_PLACEHOLDER", A, "Repeated generic placeholders",
            "Several fields use the same uninformative placeholder.",
            f"Repeated placeholder: {sorted(dup)}", "Low", 0.7))

    # System status visibility (to be confirmed by the Interaction agent)
    if not re.search(r"(success|error|progress|step|\d\s*/\s*\d|saved|confirm)",
                     alltext):
        new.append(make_issue(
            "NO_FEEDBACK", A, "No feedback or progress visible",
            "The screenshot shows no progress, success or error message.",
            "No feedback keyword in the OCR text. To be confirmed by an "
            "interaction test.",
            "High", 0.4))

    state["issues"] = state.get("issues", []) + new
    log(state, f"[heuristic] {len(new)} issues")
    return state