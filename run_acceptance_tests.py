"""
Acceptance tests AT-01 to AT-03 and checkpoint CP-5 (SRS sections 10 and 11).

All tests run in code on the saved model, so anybody can repeat them and get the same numbers.
Every message used here is a harmless simulation with defanged (inert) links.

  AT-01  a legitimate password-reset notice appears  -> report the false-positive impact
  AT-02  phishing with unfamiliar phrasing           -> assess on campaigns excluded from training
  AT-03  defanged URL / punctuation pattern changes  -> show probability shifts and the limitation
  CP-5   8 new harmless messages + controlled text perturbations

Run from the project root (after train_models.py):   python src/run_acceptance_tests.py
Results are saved in reports/acceptance_tests/ (csv files and acceptance_summary.md)
"""
import os
import re
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from src.common import (BEST_MODEL_FILE, TEST_FILE, REPORTS_DIR, ABSTAIN_LOW, ABSTAIN_HIGH,
                            load_clean, build_text_blob)
except ImportError:
    from common import (BEST_MODEL_FILE, TEST_FILE, REPORTS_DIR, ABSTAIN_LOW, ABSTAIN_HIGH,
                        load_clean, build_text_blob)

AT_DIR = os.path.join(REPORTS_DIR, "acceptance_tests")
os.makedirs(AT_DIR, exist_ok=True)

if not os.path.exists(BEST_MODEL_FILE):
    raise SystemExit("Model not found. Run train_models.py first.")
model = joblib.load(BEST_MODEL_FILE)


def probability(texts):
    return model.predict_proba(list(texts))[:, 1]


def decision(p):
    if p < ABSTAIN_LOW:
        return "SAFE"
    if p <= ABSTAIN_HIGH:
        return "ABSTAIN"
    return "PHISHING"


def md_table(df):
    """Small markdown table (no extra libraries needed)."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


summary = ["# Acceptance Test Results (ML-07 PhishShift)", "",
           f"Model file: `models/phishshift_model.joblib`. Abstain band: {ABSTAIN_LOW} to {ABSTAIN_HIGH}.",
           "All messages are harmless simulations with defanged links.", ""]

# ------------------------------------------------------------------ AT-01
at01_messages = [
    "Password reset requested. We received a request to reset the password for your staff account. If you made it, finish the reset on the official intranet page within 24 hours.",
    "Your reset code will expire in 10 minutes. Enter it in the company app only, and never share it with anyone.",
    "Urgent: your password expires tomorrow. Please change it from Settings when convenient to avoid a lockout.",
    "Password changed successfully. If this was not you, contact the helpdesk immediately.",
    "Reset instructions were sent to your registered address. Open: hxxps://intranet[.]corp-example[.]example/reset",
    "We noticed a sign-in from a new laptop. If this was you, no action is needed; otherwise ask IT to review your account.",
]
p = probability(at01_messages)
at01 = pd.DataFrame({"message": [m[:90] for m in at01_messages], "phishing_probability": p.round(3),
                     "decision": [decision(x) for x in p]})
at01["false_positive"] = at01["decision"] == "PHISHING"
at01.to_csv(os.path.join(AT_DIR, "AT-01_results.csv"), index=False)
n_fp = int(at01["false_positive"].sum())
n_abs = int((at01["decision"] == "ABSTAIN").sum())
summary += ["## AT-01 Legitimate password-reset notice", "",
            md_table(at01), "",
            f"- Wrongly flagged as phishing: **{n_fp} of {len(at01)}**; sent to manual review (abstain): **{n_abs}**.",
            "- Impact: a wrongly flagged reset notice can make a user ignore a genuine security message "
            "and adds work for the person who reviews abstained messages.", ""]

# ------------------------------------------------------------------ AT-02
test = load_clean(TEST_FILE)
test["text"] = build_text_blob(test)
unseen = test[(test["y"] == 1) & test["campaign_group"].str.upper().str.contains("UNSEEN")].copy()
unseen["phishing_probability"] = probability(unseen["text"]).round(3)
unseen["decision"] = unseen["phishing_probability"].apply(decision)
per_campaign = (unseen.groupby("campaign_group")
                .agg(messages=("y", "size"),
                     mean_probability=("phishing_probability", "mean"),
                     caught=("decision", lambda d: int((d == "PHISHING").sum())),
                     abstained=("decision", lambda d: int((d == "ABSTAIN").sum())),
                     missed=("decision", lambda d: int((d == "SAFE").sum())))
                .reset_index().round(3))
at02_new = [
    "Kindly note the vendor payment cycle has changed, and the updated beneficiary details are in the note here: hxxps://vendor-note[.]example/b",
    "Colleagues, the weekend duty chart was revised this evening; do tick your name on the sheet: hxxp://duty-sheet[.]example/t",
    "For smooth onboarding, please record your acceptance of the revised annexure at your earliest convenience: hxxps://annexure-accept[.]example/a",
    "A parcel could not be matched to your address. Kindly confirm the delivery particulars here: hxxp://parcel-particulars[.]example/c",
    "Your cooperation is requested in updating the staff directory entry, which will take two minutes: hxxps://staff-dir-update[.]example/e",
    "Please look over the shared reimbursement worksheet and add your approval note: hxxps://reimb-sheet[.]example/w",
]
p2 = probability(at02_new)
new_df = pd.DataFrame({"campaign_group": "NEW_UNFAMILIAR", "message": [m[:90] for m in at02_new],
                       "phishing_probability": p2.round(3), "decision": [decision(x) for x in p2]})
unseen_out = unseen[["campaign_group", "text", "phishing_probability", "decision"]].rename(columns={"text": "message"})
unseen_out["message"] = unseen_out["message"].str[:90]
pd.concat([unseen_out, new_df]).to_csv(os.path.join(AT_DIR, "AT-02_results.csv"), index=False)
recall_unseen = float((unseen["decision"] == "PHISHING").mean()) if len(unseen) else float("nan")
safe_unseen = float((unseen["decision"] == "SAFE").mean()) if len(unseen) else float("nan")
summary += ["## AT-02 Phishing with unfamiliar phrasing (campaigns excluded from training)", "",
            md_table(per_campaign), "",
            f"- Holdout unseen-campaign phishing: caught **{recall_unseen:.0%}**, silently marked SAFE (missed) **{safe_unseen:.0%}**.",
            "- Six new unfamiliar-wording messages (not in the corpus):", "", md_table(new_df), "",
            f"- New messages caught: {int((new_df['decision'] == 'PHISHING').sum())} of {len(new_df)}, "
            f"missed: {int((new_df['decision'] == 'SAFE').sum())}.",
            "- Limitation: the model relies on words it saw in training campaigns, so polite or business-like "
            "wording with few obvious cues is the hardest case.", ""]

# ------------------------------------------------------------------ AT-03
PERTURBATIONS = {
    "dots_written_as_dot": lambda t: t.replace("[.]", " dot "),
    "brackets_removed": lambda t: t.replace("[.]", "."),
    "scheme_case_changed": lambda t: t.replace("hxxp", "HXXP"),
    "punctuation_removed": lambda t: re.sub(r"[^\w\s]", "", t),
    "exclamation_style": lambda t: t.replace(". ", "!! ").replace(":", "!"),
    "all_uppercase": lambda t: t.upper(),
}
with_links = test[test["text"].str.contains("hxxp", case=False)]
bases = pd.concat([with_links[with_links["y"] == 1].sample(min(4, (with_links["y"] == 1).sum()), random_state=1),
                   with_links[with_links["y"] == 0].sample(min(4, (with_links["y"] == 0).sum()), random_state=1)])
rows = []
for _, r in bases.iterrows():
    p_base = float(probability([r["text"]])[0])
    for name, fn in PERTURBATIONS.items():
        p_new = float(probability([fn(r["text"])])[0])
        rows.append({"message_id": r["message_id"], "true_label": int(r["y"]), "perturbation": name,
                     "p_base": round(p_base, 3), "p_perturbed": round(p_new, 3),
                     "shift": round(p_new - p_base, 3),
                     "decision_changed": decision(p_base) != decision(p_new)})
at03 = pd.DataFrame(rows)
at03.to_csv(os.path.join(AT_DIR, "AT-03_results.csv"), index=False)
by_pert = (at03.groupby("perturbation")
           .agg(mean_abs_shift=("shift", lambda s: round(float(np.abs(s).mean()), 3)),
                max_abs_shift=("shift", lambda s: round(float(np.abs(s).max()), 3)),
                decisions_changed=("decision_changed", "sum"))
           .reset_index())
summary += ["## AT-03 Defanged URL and punctuation pattern changes", "",
            f"Base messages: {len(bases)} holdout messages that contain a defanged link; {len(PERTURBATIONS)} perturbations each.", "",
            md_table(by_pert), "",
            f"- Largest single probability shift: **{at03['shift'].abs().max():.3f}**. "
            f"Decisions changed in **{int(at03['decision_changed'].sum())} of {len(at03)}** perturbed copies.",
            "- Limitation: the model reads surface text, so small formatting changes can move the score. "
            "Treat scores near the abstain band edges as unstable.", ""]

# ------------------------------------------------------------------ CP-5
cp5 = [
    ("phishing", "Your shared workspace storage is nearly full; sign in again to confirm your account and keep access: hxxps://workspace-space[.]example/login", "punctuation_removed"),
    ("phishing", "A refund is pending for your last order. Confirm your card details here to receive it: hxxp://refund-desk[.]example/r", "exclamation_style"),
    ("phishing", "Final notice: your mailbox will be disabled unless you verify your credentials today: hxxps://mailbox-verify[.]example/v", "dots_written_as_dot"),
    ("phishing", "Tomorrow's duty roster was reshuffled, kindly confirm your slot on the sheet: hxxp://roster-confirm[.]example/s", "all_uppercase"),
    ("legitimate", "Reminder: the quarterly security training closes on Friday. Complete it on the learning portal: hxxps://lms[.]corp-example[.]example/q", "punctuation_removed"),
    ("legitimate", "Urgent maintenance tonight: the file server restarts at 11 PM, so please save your work before leaving.", "exclamation_style"),
    ("legitimate", "Your payslip for this month is ready in the HR portal: hxxps://hr[.]corp-example[.]example/payslip", "scheme_case_changed"),
    ("legitimate", "The team lunch is moved to Thursday at 1 PM in the cafeteria. Please tell the organiser if you cannot attend.", "all_uppercase"),
]
rows = []
for i, (kind, text, pert) in enumerate(cp5, start=1):
    new_text = PERTURBATIONS[pert](text)
    pb, pn = float(probability([text])[0]), float(probability([new_text])[0])
    rows.append({"id": f"CP5-{i}", "type": kind, "perturbation": pert, "p_base": round(pb, 3),
                 "p_perturbed": round(pn, 3), "shift": round(pn - pb, 3),
                 "decision_base": decision(pb), "decision_perturbed": decision(pn)})
cp5_df = pd.DataFrame(rows)
cp5_df.to_csv(os.path.join(AT_DIR, "CP-5_results.csv"), index=False)
summary += ["## CP-5 Eight new harmless messages with controlled perturbations", "", md_table(cp5_df), "",
            f"- Decision changed after perturbation in **{int((cp5_df['decision_base'] != cp5_df['decision_perturbed']).sum())} of 8** messages.", ""]

with open(os.path.join(AT_DIR, "acceptance_summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary))

print("AT-01 false positives:", n_fp, "of", len(at01), "| abstained:", n_abs)
print("AT-02 unseen phishing caught:", f"{recall_unseen:.0%}", "| missed:", f"{safe_unseen:.0%}")
print("AT-03 largest shift:", round(float(at03['shift'].abs().max()), 3),
      "| decisions changed:", int(at03['decision_changed'].sum()), "of", len(at03))
print("CP-5 decisions changed:", int((cp5_df['decision_base'] != cp5_df['decision_perturbed']).sum()), "of 8")
print("Saved results in", AT_DIR)
