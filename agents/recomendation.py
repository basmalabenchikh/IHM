from state import log

RECO = {
    "REQ_MARKER": "Add a consistent '*' marker on required fields and explain it "
                  "near the form.",
    "BTN_STYLE": "Use the same shape, height and spacing; a filled style for the "
                 "primary action and a secondary style for Cancel.",
    "BTN_CASE": "Use one capitalisation style for button labels "
                "(e.g. 'Submit' / 'Cancel').",
    "LOW_CONTRAST": "Darken the text to reach a contrast ratio of at least 4.5:1 "
                    "(WCAG AA).",
    "SMALL_TARGET": "Enlarge the target to at least 24x24 CSS px "
                    "(ideally 44x44 on mobile).",
    "MISALIGN": "Align the fields on a common grid.",
    "SPACING": "Use a constant spacing step (multiples of 8 px).",
    "NO_LABEL": "Add a visible, explicit label above each field.",
    "AMBIG_LABEL": "Make the label more specific "
                   "(e.g. 'Date of birth' instead of 'Date').",
    "AMBIG_PLACEHOLDER": "Use helpful examples (e.g. 'name@university.dz'); "
                         "never use a placeholder as a label.",
    "NO_FEEDBACK": "Show inline validation and a clear confirmation after "
                   "submission.",
    "DOM_NO_LABEL": "Associate a <label for=...> or an aria-label with every field.",
    "NATIVE_ONLY": "Show inline error messages linked to the field "
                   "(aria-describedby).",
}
DEFAULT_RECO = "Review this element against the relevant usability guideline."
ORDER = {"High": 0, "Medium": 1, "Low": 2}


def run(state):
    for i in state["issues"]:
        i["recommendation"] = RECO.get(i["code"], DEFAULT_RECO)
    state["issues"].sort(key=lambda i: (ORDER.get(i["severity"], 3), -i["confidence"]))
    log(state, "[recommendation] recommendations added and sorted")
    return state