"""
FR-02, FR-03, FR-05: evaluate every model on the campaign-separated holdout test.

Creates:
  reports/results_table.csv        model comparison (the results table)
  reports/campaign_breakdown.csv   accuracy per unseen campaign
  reports/error_examples.csv       missed phishing and wrongly flagged legitimate messages
  reports/figures/*.png            labelled charts for the report and the dashboard

Run from the project root (after split_campaigns.py and train_models.py):
    python src/evaluate.py
"""
import glob
import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

try:
    from src.common import (DEDUP_FILE, TRAIN_FILE, TEST_FILE, CANDIDATE_DIR, MODELS_DIR, REPORTS_DIR,
                            FIG_DIR, SETTINGS_FILE, ABSTAIN_LOW, ABSTAIN_HIGH, load_clean,
                            build_text_blob, rule_proba, is_urgent)
except ImportError:
    from common import (DEDUP_FILE, TRAIN_FILE, TEST_FILE, CANDIDATE_DIR, MODELS_DIR, REPORTS_DIR,
                        FIG_DIR, SETTINGS_FILE, ABSTAIN_LOW, ABSTAIN_HIGH, load_clean,
                        build_text_blob, rule_proba, is_urgent)

RULE_NAME = "Rule baseline"

os.makedirs(FIG_DIR, exist_ok=True)

test = load_clean(TEST_FILE)
texts = build_text_blob(test)
y = test["y"].values
urgent_mask = np.array([is_urgent(t) for t in texts])
legit_mask = (y == 0)

# ---------------- the rule baseline (models/baseline_rules.py) ----------------
def rule_baseline_probas(df, fallback_texts):
    """Use models/baseline_rules.py. If it cannot be imported, use the simple text rules in common.py."""
    try:
        sys.path.insert(0, MODELS_DIR)
        from baseline_rules import score_message_rules
        out = []
        for _, r in df.iterrows():
            res = score_message_rules(str(r["subject_or_title"]), str(r["body_text"]),
                                      str(r["sanitized_url_features"]), str(r["sender_domain_type"]))
            out.append(res["rule_prob_phishing"])
        return np.array(out), "models/baseline_rules.py"
    except Exception as err:
        print("baseline_rules.py not used (" + str(err) + "), using text rules from common.py")
        return np.array(rule_proba(fallback_texts)), "common.py text rules"


rule_p, rule_source = rule_baseline_probas(test, texts)
print("Rule baseline source:", rule_source)

# ---------------- collect probabilities for each model ----------------
probas = {RULE_NAME: rule_p}
names = {"tfidf_logreg": "TF-IDF + Logistic Regression",
         "tfidf_char_nb": "TF-IDF (char) + Naive Bayes"}
for path in sorted(glob.glob(os.path.join(CANDIDATE_DIR, "*.joblib"))):
    key = os.path.splitext(os.path.basename(path))[0]
    model = joblib.load(path)
    probas[names.get(key, key)] = model.predict_proba(texts)[:, 1]

if len(probas) == 1:
    print("No trained models found in models/candidates. Run train_models.py first.")

# ---------------- results table ----------------
rows = []
for name, p in probas.items():
    pred = (p >= 0.5).astype(int)
    answered = ~((p >= ABSTAIN_LOW) & (p <= ABSTAIN_HIGH))
    acc_answered = accuracy_score(y[answered], pred[answered]) if answered.sum() > 0 else float("nan")
    fp_legit = ((pred == 1) & legit_mask).sum()
    fp_urgent = ((pred == 1) & legit_mask & urgent_mask).sum()
    n_urgent_legit = (legit_mask & urgent_mask).sum()
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        auc = float("nan")
    rows.append({
        "Model": name,
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "Accuracy": accuracy_score(y, pred),
        "ROC_AUC": auc,
        "FPR_legitimate": fp_legit / max(legit_mask.sum(), 1),
        "FPR_urgent_legitimate": (fp_urgent / n_urgent_legit) if n_urgent_legit else float("nan"),
        "Urgent_legit_count": int(n_urgent_legit),
        "Abstain_rate": 1 - answered.mean(),
        "Accuracy_when_answered": acc_answered,
        "Test_rows": len(y),
    })
results = pd.DataFrame(rows).round(3)
results.to_csv(os.path.join(REPORTS_DIR, "results_table.csv"), index=False)
print(results.to_string(index=False))

# ---------------- which model is the chosen one ----------------
best_key = "TF-IDF + Logistic Regression"
if os.path.exists(SETTINGS_FILE):
    with open(SETTINGS_FILE, encoding="utf-8") as f:
        chosen = json.load(f).get("chosen_model")
    best_key = names.get(chosen, best_key)
if best_key not in probas:
    best_key = [k for k in probas if k != RULE_NAME][0] if len(probas) > 1 else RULE_NAME
best_p = probas[best_key]
best_pred = (best_p >= 0.5).astype(int)
print("\nChosen model used for confusion matrix and errors:", best_key)

# ---------------- per campaign breakdown ----------------
camp = test.assign(pred=best_pred)
breakdown = (camp.groupby("campaign_group")
             .apply(lambda g: pd.Series({"rows": len(g),
                                         "phishing_rows": int(g["y"].sum()),
                                         "accuracy": round((g["y"] == g["pred"]).mean(), 3)}),
                    include_groups=False)
             .reset_index())
breakdown.to_csv(os.path.join(REPORTS_DIR, "campaign_breakdown.csv"), index=False)

# ---------------- error examples (report needs 3) ----------------
errors = []
fn_idx = np.where((y == 1) & (best_pred == 0))[0]
fp_idx = np.where((y == 0) & (best_pred == 1))[0]
for i in fn_idx[np.argsort(best_p[fn_idx])][:3]:
    errors.append({"error_type": "Missed phishing (false negative)", "campaign_group": test["campaign_group"].iloc[i],
                   "phishing_probability": round(float(best_p[i]), 3), "text": texts[i][:200]})
for i in fp_idx[np.argsort(-best_p[fp_idx])][:3]:
    errors.append({"error_type": "Legitimate flagged (false positive)", "campaign_group": test["campaign_group"].iloc[i],
                   "phishing_probability": round(float(best_p[i]), 3), "text": texts[i][:200]})
pd.DataFrame(errors).to_csv(os.path.join(REPORTS_DIR, "error_examples.csv"), index=False)

# ---------------- figures ----------------
teal, red, grey = "#2a9d8f", "#e76f51", "#8d99ae"

# 1. class balance (all data)
full = load_clean(DEDUP_FILE)
counts = full["y"].map({0: "Legitimate", 1: "Phishing"}).value_counts()
plt.figure(figsize=(5, 4))
plt.bar(counts.index, counts.values, color=[teal if k == "Legitimate" else red for k in counts.index])
plt.title("Class balance of the deduplicated corpus")
plt.xlabel("Message class")
plt.ylabel("Number of messages")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_class_balance.png"), dpi=150)
plt.close()

# 2. message length by class
plt.figure(figsize=(6, 4))
lengths = full["body_text"].fillna("").astype(str).str.len()
plt.hist(lengths[full["y"] == 0], bins=30, alpha=0.7, label="Legitimate", color=teal)
plt.hist(lengths[full["y"] == 1], bins=30, alpha=0.7, label="Phishing", color=red)
plt.title("Message length distribution by class")
plt.xlabel("Body length (characters)")
plt.ylabel("Number of messages")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_message_length.png"), dpi=150)
plt.close()

# 3. campaign sizes, coloured by split
train_groups = set(load_clean(TRAIN_FILE)["campaign_group"].astype(str))
sizes = full["campaign_group"].astype(str).value_counts().head(20)
colors = [grey if g in train_groups else red for g in sizes.index]
plt.figure(figsize=(8, 4))
plt.bar(sizes.index, sizes.values, color=colors)
plt.title("Messages per campaign (grey = train, red = holdout test)")
plt.xlabel("Campaign group")
plt.ylabel("Number of messages")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_campaign_sizes.png"), dpi=150)
plt.close()

# 4. confusion matrix of the chosen model on unseen campaigns
cm = confusion_matrix(y, best_pred, labels=[0, 1])
plt.figure(figsize=(4.5, 4))
plt.imshow(cm, cmap="Blues")
for r in range(2):
    for c in range(2):
        plt.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=14)
plt.xticks([0, 1], ["Legitimate", "Phishing"])
plt.yticks([0, 1], ["Legitimate", "Phishing"])
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("Confusion matrix on unseen campaigns\n(" + best_key + ")")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_confusion_matrix.png"), dpi=150)
plt.close()

# 5. model comparison
plot_df = results.set_index("Model")[["Precision", "Recall", "F1"]]
plot_df.plot(kind="bar", figsize=(8, 4.5), color=[teal, red, grey])
plt.title("Model comparison on the campaign-separated holdout")
plt.xlabel("Model")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_model_comparison.png"), dpi=150)
plt.close()

print("\nSaved: results_table.csv, campaign_breakdown.csv, error_examples.csv and 5 figures in reports/figures")