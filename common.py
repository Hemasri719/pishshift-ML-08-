"""
Shared helpers for the PhishShift project (ML-07).
Used by split_campaigns.py, train_models.py and evaluate.py.
"""
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
CANDIDATE_DIR = os.path.join(MODELS_DIR, "candidates")
REPORTS_DIR = os.path.join(ROOT, "reports")
FIG_DIR = os.path.join(REPORTS_DIR, "figures")

DEDUP_FILE = os.path.join(DATA_DIR, "deduplicated.csv")
TRAIN_FILE = os.path.join(DATA_DIR, "train.csv")
TEST_FILE = os.path.join(DATA_DIR, "test_holdout.csv")
BEST_MODEL_FILE = os.path.join(MODELS_DIR, "phishshift_model.joblib")
SETTINGS_FILE = os.path.join(REPORTS_DIR, "experiment_settings.json")

# FR-04: probability band where the system abstains (0 to 1 scale)
ABSTAIN_LOW = 0.35
ABSTAIN_HIGH = 0.65

POSITIVE_LABELS = {"1", "phish", "phishing", "malicious", "spam", "true", "yes", "suspicious"}


def load_clean(path):
    """Read a csv, check the columns we need and add a 0/1 column called y (1 = phishing)."""
    if not os.path.exists(path):
        raise SystemExit("File not found: " + path)
    df = pd.read_csv(path)
    needed = ["body_text", "label", "campaign_group"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit("Missing columns " + str(missing) + " in " + path +
                         "\nColumns found: " + str(list(df.columns)))
    for col in ["subject_or_title", "channel"]:
        if col not in df.columns:
            df[col] = ""
    labels = df["label"].astype(str).str.strip().str.lower().replace({"1.0": "1"})
    df["y"] = labels.isin(POSITIVE_LABELS).astype(int)
    if df["y"].nunique() < 2:
        raise SystemExit("Only one class found after reading labels. Label values seen: "
                         + str(sorted(labels.unique())[:10]))
    return df


def build_text_blob(df):
    """Text given to the models: subject + body. The dashboard builds the same text."""
    subject = df["subject_or_title"].fillna("").astype(str)
    body = df["body_text"].fillna("").astype(str)
    return (subject + " " + body).str.strip().tolist()


# ---------------- rule baseline (same rules as the dashboard) ----------------
URL_RE = re.compile(r"https?://[^\s]+|hxxps?://[^\s]+|www\.[^\s]+", re.I)
URGENT_WORDS = ["urgent", "immediately", "verify", "suspended", "locked", "expire",
                "act now", "final notice", "within 24"]
SECRET_WORDS = ["password", "otp", "pin", "cvv", "bank", "login", "card number", "kyc"]
PRIZE_WORDS = ["winner", "prize", "lottery", "free gift", "claim", "refund"]
SHORT_LINKS = ["bit.ly", "tinyurl", "goo.gl", "t.co", "cutt.ly", "rb.gy"]
BAD_ENDINGS = [".xyz", ".top", ".click", ".tk", ".ml", ".gq"]


def rule_score(text):
    """Simple rule based risk score from 0 to 99."""
    score = 0
    low = text.lower()
    for link in URL_RE.findall(text):
        link = link.lower().replace("hxxp", "http").replace("[.]", ".")
        if re.search(r"\d+\.\d+\.\d+\.\d+", link):
            score += 30
        if any(s in link for s in SHORT_LINKS):
            score += 22
        if any(e in link for e in BAD_ENDINGS):
            score += 20
        if "@" in link:
            score += 20
        if link.startswith("http://"):
            score += 8
        if link.count("-") >= 2:
            score += 10
    found = [w for w in URGENT_WORDS if w in low]
    if found:
        score += min(24, 8 * len(found))
    found = [w for w in SECRET_WORDS if w in low]
    if found:
        score += min(15, 5 * len(found))
    found = [w for w in PRIZE_WORDS if w in low]
    if found:
        score += min(16, 8 * len(found))
    if text.count("!") >= 3:
        score += 5
    return min(score, 99)


def rule_proba(texts):
    """Rule score as a probability between 0 and 1 (so it can be compared with the ML models)."""
    return [rule_score(t) / 100 for t in texts]


def is_urgent(text):
    """True if the message uses urgent wording (used for FR-05)."""
    low = text.lower()
    return any(w in low for w in URGENT_WORDS)