"""
FR-03: campaign-separated split.
Whole campaigns go either to train or to the holdout test, never both,
so the test shows how the model handles campaigns it has never seen.

Campaign groups whose name contains "UNSEEN" are always put in the test set
(these are the unfamiliar-wording campaigns written for AT-02 and FR-05).
If that gives less than 25% of the rows, more campaigns are added at random
(fixed seed) until the test set is about 30%.

Run from the project root:   python src/split_campaigns.py
"""
import os
import random

import pandas as pd

try:
    from src.common import DEDUP_FILE, TRAIN_FILE, TEST_FILE, REPORTS_DIR, load_clean
except ImportError:
    from common import DEDUP_FILE, TRAIN_FILE, TEST_FILE, REPORTS_DIR, load_clean

SEED = 42
TARGET_TEST_SHARE = 0.30

df = load_clean(DEDUP_FILE)
df["campaign_group"] = df["campaign_group"].astype(str)
sizes = df.groupby("campaign_group").size()
print("Rows:", len(df), "| campaigns:", len(sizes))
if len(sizes) < 4:
    raise SystemExit("Need at least 4 different campaign_group values to split.")

# 1. campaigns marked UNSEEN always go to the test set
test_groups = [g for g in sizes.index if "UNSEEN" in g.upper()]

# 2. add random campaigns until the test share reaches the target
rest = [g for g in sizes.index if g not in test_groups]
random.Random(SEED).shuffle(rest)
while sizes[test_groups].sum() / len(df) < TARGET_TEST_SHARE - 0.02 and len(rest) > 2:
    test_groups.append(rest.pop())

test = df[df["campaign_group"].isin(test_groups)]
train = df[~df["campaign_group"].isin(test_groups)]

for name, part in [("train", train), ("test", test)]:
    if part["y"].sum() < 10 or (part["y"] == 0).sum() < 10:
        raise SystemExit("The " + name + " split has too few rows of one class.")

# proof that no campaign is in both sets
overlap = set(train["campaign_group"]) & set(test["campaign_group"])
assert len(overlap) == 0, "Campaign overlap found: " + str(overlap)

train.to_csv(TRAIN_FILE, index=False)
test.to_csv(TEST_FILE, index=False)

summary = pd.DataFrame([
    {"split": "train", "rows": len(train), "phishing": int(train["y"].sum()),
     "legitimate": int((train["y"] == 0).sum()), "campaigns": train["campaign_group"].nunique()},
    {"split": "holdout_test", "rows": len(test), "phishing": int(test["y"].sum()),
     "legitimate": int((test["y"] == 0).sum()), "campaigns": test["campaign_group"].nunique()},
])
os.makedirs(REPORTS_DIR, exist_ok=True)
summary.to_csv(os.path.join(REPORTS_DIR, "split_summary.csv"), index=False)

print(summary.to_string(index=False))
print("Holdout campaigns:", sorted(test_groups))
print("Campaign overlap between train and test: 0 (checked)")
print("Saved:", TRAIN_FILE)
print("Saved:", TEST_FILE)
