"""
Baseline: a SINGLE vision-language model, same screenshots, same ground truth,
same categories and same metrics as evaluate.py (fair comparison).

Usage:
    pip install anthropic
    set ANTHROPIC_API_KEY=...            (Windows)   /  export ANTHROPIC_API_KEY=...
    python baseline_vlm.py               # runs the baseline (RUNS repetitions)
    python baseline_vlm.py --compare     # prints agentic vs baseline side by side
"""
import argparse
import base64
import glob
import itertools
import json
import os
import re

from evaluate import prf          # same P/R/F1 function as the agentic system

IMG_DIR = "data/examples"
GT_DIR = "data/ground_truth"
RUNS = 3
MODEL = os.environ.get("VLM_MODEL", "claude-sonnet-5-5")   # document the exact model/version in your report
MAX_TOKENS = 1500

# Same categories as evaluate.CATEGORY values -> matching is category-level for both systems.
CATEGORIES = ["buttons", "contrast", "required", "feedback",
              "labels", "placeholder", "layout", "target"]

# ----------------------------------------------------------------------------
# DOCUMENTED PROMPT (put it verbatim in your report / appendix)
# ----------------------------------------------------------------------------
PROMPT = f"""You are an expert in Human-Computer Interaction performing a heuristic
usability evaluation of ONE screenshot of a graphical interface.

Report only usability problems that are supported by what is visible.
If the screenshot does not give enough evidence, you may still report it,
but set "status" to "possible issue" instead of "verified".
If the interface has no problem, return an empty list.

Each issue MUST use exactly one of these categories:
- buttons: inconsistent button style (shape, colour, size, capitalisation) or unclear primary/secondary hierarchy
- contrast: text/placeholder/button text with insufficient contrast (WCAG AA 4.5:1)
- required: required fields not indicated
- feedback: no visible feedback, progress, success or error state
- labels: missing or ambiguous field labels
- placeholder: repeated/generic/uninformative placeholders
- layout: misalignment or irregular spacing
- target: interactive targets too small

Severity scale: High = blocks or seriously risks task completion;
Medium = notable friction or error risk; Low = minor inconsistency.

Answer with JSON ONLY (no markdown fences, no text around it), in this schema:
{{"issues": [
  {{"category": "<one of {CATEGORIES}>",
    "claim": "<the problem in one sentence>",
    "evidence": "<what you see in the screenshot>",
    "severity": "High|Medium|Low",
    "recommendation": "<one concrete fix>",
    "confidence": <number between 0 and 1>,
    "status": "verified|possible issue"}}
]}}"""


def _media_type(path):
    ext = os.path.splitext(path)[1].lower()
    return {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(ext.lstrip("."), "image/png")


def _parse(text):
    """Tolerant JSON parsing: strip fences, then take the outermost {...}."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return []
    try:
        issues = json.loads(m.group(0)).get("issues", [])
    except json.JSONDecodeError:
        return []
    return [i for i in issues if i.get("category") in CATEGORIES]


def ask_vlm(client, image_path):
    with open(image_path, "rb") as fh:
        b64 = base64.standard_b64encode(fh.read()).decode()
    resp = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64",
                                          "media_type": _media_type(image_path),
                                          "data": b64}},
            {"type": "text", "text": PROMPT},
        ]}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    return _parse(text)


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def run_baseline():
    import anthropic
    client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY

    TP = FP = FN = 0
    results = []
    for gt_path in sorted(glob.glob(os.path.join(GT_DIR, "*.json"))):
        gt = json.load(open(gt_path, encoding="utf-8"))
        image = os.path.join(IMG_DIR, gt["image"])
        if not os.path.exists(image):
            print("missing image:", image)
            continue
        gt_cats = {g["category"] for g in gt["issues"]}

        raw_runs = [ask_vlm(client, image) for _ in range(RUNS)]
        cat_runs = [{i["category"] for i in r} for r in raw_runs]
        pred = cat_runs[0]                       # same convention as evaluate.py (run 0)

        stable = all(r == pred for r in cat_runs)
        pair_j = [jaccard(a, b) for a, b in itertools.combinations(cat_runs, 2)]
        stability = round(sum(pair_j) / len(pair_j), 3)

        tp, fp, fn = len(pred & gt_cats), len(pred - gt_cats), len(gt_cats - pred)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        row = {"image": gt["image"], "P/R/F1": prf(tp, fp, fn),
               "FP": sorted(pred - gt_cats), "FN": sorted(gt_cats - pred),
               "stable": stable, "mean_pairwise_jaccard": stability,
               "n_issues_run0": len(raw_runs[0]),
               "raw_run0": raw_runs[0]}          # keep text for human actionability rating
        results.append(row)
        print({k: v for k, v in row.items() if k != "raw_run0"})

    micro = prf(TP, FP, FN)
    print("BASELINE MICRO P/R/F1 =", micro)
    json.dump({"model": MODEL, "runs": RUNS, "prompt": PROMPT,
               "per_image": results, "micro": micro},
              open("baseline_results.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)


def compare():
    a = json.load(open("evaluation_results.json", encoding="utf-8"))
    b = json.load(open("baseline_results.json", encoding="utf-8"))
    bmap = {r["image"]: r for r in b["per_image"]}
    print(f"{'image':28} {'agentic P/R/F1':24} {'VLM P/R/F1':24} stable(agentic/VLM)")
    for r in a["per_image"]:
        o = bmap.get(r["image"])
        if o:
            print(f"{r['image']:28} {str(r['P/R/F1']):24} {str(o['P/R/F1']):24} "
                  f"{r['stable']}/{o['stable']}")
    print("MICRO agentic:", a["micro"], "| MICRO VLM:", b["micro"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    compare() if args.compare else run_baseline()
