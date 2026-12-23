"""
Evaluate the saved model on a NEW csv file, for example the unseen campaign and the
different legitimate message set that the mentor assigns (SRS section 8).

Usage (from the project root):
    python src/evaluate_external.py path/to/mentor_file.csv

Columns:  body_text (required)
          subject_or_title, channel, campaign_group (optional)
          label (optional, 1/0 or phishing/legitimate). Without a label only predictions are made.

Links are defanged before scoring and before saving, so nothing live is stored.
Results: reports/external_eval/predictions.csv and reports/external_eval/summary.md
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

try:
    from src.common import BEST_MODEL_FILE, REPORTS_DIR, ABSTAIN_LOW, ABSTAIN_HIGH, POSITIVE_LABELS, is_urgent
    from src.sanitize_and_validate import defang_text
except ImportError:
    from common import BEST_MODEL_FILE, REPORTS_DIR, ABSTAIN_LOW, ABSTAIN_HIGH, POSITIVE_LABELS, is_urgent
    from sanitize_and_validate import defang_text

NEGATIVE_LABELS = {"0", "legit", "legitimate", "benign", "ham", "safe", "false", "no", "normal"}

if len(sys.argv) < 2:
    raise SystemExit("Usage: python src/evaluate_external.py path/to/file.csv")
path = sys.argv[1]
if not os.path.exists(path):
    raise SystemExit("File not found: " + path)
if not os.path.exists(BEST_MODEL_FILE):
    raise SystemExit("Model not found. Run train_models.py first.")

model = joblib.load(BEST_MODEL_FILE)
df = pd.read_csv(path)
if "body_text" not in df.columns:
    raise SystemExit("The file needs a body_text column. Columns found: " + str(list(df.columns)))
if "subject_or_title" not in df.columns:
    df["subject_or_title"] = ""

subject = df["subject_or_title"].fillna("").astype(str).map(defang_text)
body = df["body_text"].fillna("").astype(str).map(defang_text)
texts = (subject + " " + body).str.strip().tolist()

p = model.predict_proba(texts)[:, 1]
decision = np.where(p < ABSTAIN_LOW, "SAFE", np.where(p <= ABSTAIN_HIGH, "ABSTAIN", "PHISHING"))

out = df.copy()
out["subject_or_title"] = subject
out["body_text"] = body
out["phishing_probability"] = p.round(3)
out["decision"] = decision
out_dir = os.path.join(REPORTS_DIR, "external_eval")
os.makedirs(out_dir, exist_ok=True)

lines = ["# External evaluation summary", "", f"File: `{os.path.basename(path)}`  |  rows: {len(df)}",
         f"Abstain band: {ABSTAIN_LOW} to {ABSTAIN_HIGH}", "",
         f"- Decisions: PHISHING {int((decision == 'PHISHING').sum())}, "
         f"ABSTAIN {int((decision == 'ABSTAIN').sum())}, SAFE {int((decision == 'SAFE').sum())}"]

if "label" in df.columns:
    raw = df["label"].astype(str).str.strip().str.lower().replace({"1.0": "1", "0.0": "0"})
    unknown = sorted(set(raw) - POSITIVE_LABELS - NEGATIVE_LABELS)
    if unknown:
        print("Warning: label values treated as legitimate (0):", unknown[:5])
    y = raw.isin(POSITIVE_LABELS).astype(int).values
    out["true_label"] = y
    pred = (p >= 0.5).astype(int)
    answered = ~((p >= ABSTAIN_LOW) & (p <= ABSTAIN_HIGH))
    legit = (y == 0)
    urgent = np.array([is_urgent(t) for t in texts])
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    lines += ["", "## Metrics (threshold 0.5)", "",
              f"- Precision {precision_score(y, pred, zero_division=0):.3f}, Recall {recall_score(y, pred, zero_division=0):.3f}, "
              f"F1 {f1_score(y, pred, zero_division=0):.3f}, Accuracy {accuracy_score(y, pred):.3f}",
              f"- Confusion matrix: TP {tp}, FN {fn}, FP {fp}, TN {tn}",
              f"- False-positive rate on legitimate messages: {fp / max(int(legit.sum()), 1):.3f}",
              f"- Legitimate urgent-sounding messages: {int((legit & urgent).sum())}; "
              f"flagged as phishing: {int(((pred == 1) & legit & urgent).sum())}",
              f"- Abstain rate: {1 - answered.mean():.3f}; accuracy on answered messages: "
              f"{accuracy_score(y[answered], pred[answered]) if answered.sum() else float('nan'):.3f}"]
    if "campaign_group" in df.columns:
        lines += ["", "## Per campaign accuracy (threshold 0.5)", ""]
        tmp = pd.DataFrame({"campaign_group": df["campaign_group"], "ok": (pred == y)})
        for name, g in tmp.groupby("campaign_group"):
            lines.append(f"- {name}: {g['ok'].mean():.3f} ({len(g)} messages)")

out.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
print("\nSaved in", out_dir)
