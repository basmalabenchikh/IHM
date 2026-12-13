import glob
import json
import os

from pipeline import analyse

IMG_DIR = "data/examples"
GT_DIR = "data/ground_truth"
RUNS = 3

CATEGORY = {
    "BTN_STYLE": "buttons", "BTN_CASE": "buttons",
    "LOW_CONTRAST": "contrast", "REQ_MARKER": "required",
    "NO_FEEDBACK": "feedback", "NATIVE_ONLY": "feedback",
    "AMBIG_LABEL": "labels", "NO_LABEL": "labels", "DOM_NO_LABEL": "labels",
    "AMBIG_PLACEHOLDER": "placeholder",
    "MISALIGN": "layout", "SPACING": "layout", "SMALL_TARGET": "target",
}


def categories(issues):
    return {CATEGORY.get(i["code"], i["code"]) for i in issues}


def prf(tp, fp, fn):
    if tp + fp + fn == 0:         
        return 1.0, 1.0, 1.0
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f1, 3)


def main():
    TP = FP = FN = 0
    results = []
    for gt_path in sorted(glob.glob(os.path.join(GT_DIR, "*.json"))):
        gt = json.load(open(gt_path, encoding="utf-8"))
        image = os.path.join(IMG_DIR, gt["image"])
        if not os.path.exists(image):
            print("missing image:", image)
            continue
        gt_cats = {g["category"] for g in gt["issues"]}

        runs = [categories(analyse(image, None, "out")["issues"]) for _ in range(RUNS)]
        pred = runs[0]
        stable = all(r == pred for r in runs)

        tp, fp, fn = len(pred & gt_cats), len(pred - gt_cats), len(gt_cats - pred)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        row = {"image": gt["image"], "P/R/F1": prf(tp, fp, fn),
               "FP": sorted(pred - gt_cats), "FN": sorted(gt_cats - pred),
               "stable": stable}
        results.append(row)
        print(row)

    micro = prf(TP, FP, FN)
    print("MICRO P/R/F1 =", micro)
    json.dump({"per_image": results, "micro": micro},
              open("evaluation_results.json", "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()