"""
FR-02: train and compare models on the TRAIN split only.

Models compared (the rule baseline is added later in evaluate.py):
  1. TF-IDF word n-grams + Logistic Regression   (the linear classifier)
  2. TF-IDF character n-grams + Naive Bayes      (third model, handles odd spellings / obfuscation)

The best model is chosen by grouped cross-validation on the training campaigns
(never by looking at the holdout test). It is saved as models/phishshift_model.joblib
so the dashboard can load it.

Run from the project root:   python src/train_models.py
"""
import json
import os
import warnings

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

try:
    from src.common import (TRAIN_FILE, MODELS_DIR, CANDIDATE_DIR, BEST_MODEL_FILE,
                            SETTINGS_FILE, REPORTS_DIR, load_clean, build_text_blob)
except ImportError:
    from common import (TRAIN_FILE, MODELS_DIR, CANDIDATE_DIR, BEST_MODEL_FILE,
                        SETTINGS_FILE, REPORTS_DIR, load_clean, build_text_blob)

SEED = 42
warnings.filterwarnings("ignore", category=FutureWarning)


def make_logreg():
    """Logistic Regression with regularisation strength 2.0 (C=2.0, or alpha=0.5 in newer scikit-learn)."""
    try:
        return LogisticRegression(alpha=0.5, max_iter=1000, class_weight="balanced", random_state=SEED)
    except TypeError:
        return LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=SEED)


candidates = {
    "tfidf_logreg": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", make_logreg()),
    ]),
    "tfidf_char_nb": Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ("clf", MultinomialNB(alpha=0.5)),
    ]),
}

train = load_clean(TRAIN_FILE)
X = np.array(build_text_blob(train), dtype=object)
y = train["y"].values
groups = train["campaign_group"].astype(str).values

n_splits = min(5, len(set(groups)))
if n_splits < 2:
    raise SystemExit("Need at least 2 campaigns in the training data.")
cv = GroupKFold(n_splits=n_splits)

print("Training rows:", len(train), "| campaigns:", len(set(groups)), "| CV folds:", n_splits)

cv_scores = {}
for name, pipe in candidates.items():
    scores = []
    for tr, va in cv.split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        model = clone(pipe).fit(list(X[tr]), y[tr])
        scores.append(f1_score(y[va], model.predict(list(X[va])), zero_division=0))
    cv_scores[name] = float(np.mean(scores)) if scores else 0.0
    print(name, "grouped CV F1 =", round(cv_scores[name], 3))

best_name = max(cv_scores, key=cv_scores.get)
print("Best model by grouped CV:", best_name)

os.makedirs(CANDIDATE_DIR, exist_ok=True)
for name, pipe in candidates.items():
    fitted = clone(pipe).fit(list(X), y)
    joblib.dump(fitted, os.path.join(CANDIDATE_DIR, name + ".joblib"))
    if name == best_name:
        joblib.dump(fitted, BEST_MODEL_FILE)

# experiment settings (task T4: reproducible split and logged settings)
settings = {
    "seed": SEED,
    "train_rows": int(len(train)),
    "train_campaigns": int(len(set(groups))),
    "cv_folds": n_splits,
    "text_input": "subject_or_title + body_text",
    "models": {
        "tfidf_logreg": "TfidfVectorizer(word 1-2 grams, min_df=2, sublinear_tf) + LogisticRegression(strength C=2.0, class_weight=balanced)",
        "tfidf_char_nb": "TfidfVectorizer(char_wb 3-5 grams, min_df=2, sublinear_tf) + MultinomialNB(alpha=0.5)",
    },
    "grouped_cv_f1": cv_scores,
    "chosen_model": best_name,
}
os.makedirs(REPORTS_DIR, exist_ok=True)
with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
    json.dump(settings, f, indent=2)

print("Saved best model to:", BEST_MODEL_FILE)
print("Saved settings to:", SETTINGS_FILE)