import cv2

from agents.accessibility import MIN_CONTRAST
from checks.contrast import region_contrast
from state import log

REQUIRED = ["claim", "evidence", "severity", "recommendation", "confidence"]


def run(state):
    img = cv2.imread(state["image_path"])
    seen, valid, dropped = set(), [], []

    for i in state["issues"]:
        # 1) completeness
        if any(not i.get(k) for k in REQUIRED):
            dropped.append((i["code"], "missing required field"))
            continue
        # 2) duplicates
        key = (i["code"], tuple(i["bbox"]) if i["bbox"] else i["title"])
        if key in seen:
            dropped.append((i["code"], "duplicate"))
            continue
        seen.add(key)
        # 3) re-measure contrast
        if i["code"] == "LOW_CONTRAST" and i["bbox"]:
            x, y, w, h = i["bbox"]
            if "placeholder" in i["title"].lower():
                r = region_contrast(img, [x + 6, y + 6, w - 12, h - 12], min_diff=8)
            else:
                r = region_contrast(img, i["bbox"])
            if r is None or r[0] >= MIN_CONTRAST:
                dropped.append((i["code"], "re-measured: contrast is sufficient"))
                continue
        # 4) status
        i["status"] = "verified" if i["measured"] else "possible issue"
        valid.append(i)

    # 5) a measured NO_FEEDBACK (interaction) replaces the "possible" one
    if any(i["code"] == "NO_FEEDBACK" and i["measured"] for i in valid):
        valid = [i for i in valid
                 if not (i["code"] == "NO_FEEDBACK" and not i["measured"])]

    for n, i in enumerate(valid, 1):
        i["id"] = f"U-{n:02d}"

    state["issues"] = valid
    state["dropped"] = dropped
    log(state, f"[validation] {len(valid)} kept, {len(dropped)} dropped: {dropped}")
    return state