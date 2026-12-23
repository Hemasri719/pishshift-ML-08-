# Acceptance Test Results (ML-07 PhishShift)

Model file: `models/phishshift_model.joblib`. Abstain band: 0.35 to 0.65.
All messages are harmless simulations with defanged links.

## AT-01 Legitimate password-reset notice

| message | phishing_probability | decision | false_positive |
|---|---|---|---|
| Password reset requested. We received a request to reset the password for your staff accou | 0.197 | SAFE | False |
| Your reset code will expire in 10 minutes. Enter it in the company app only, and never sha | 0.2 | SAFE | False |
| Urgent: your password expires tomorrow. Please change it from Settings when convenient to  | 0.495 | ABSTAIN | False |
| Password changed successfully. If this was not you, contact the helpdesk immediately. | 0.381 | ABSTAIN | False |
| Reset instructions were sent to your registered address. Open: hxxps://intranet[.]corp-exa | 0.199 | SAFE | False |
| We noticed a sign-in from a new laptop. If this was you, no action is needed; otherwise as | 0.742 | PHISHING | True |

- Wrongly flagged as phishing: **1 of 6**; sent to manual review (abstain): **2**.
- Impact: a wrongly flagged reset notice can make a user ignore a genuine security message and adds work for the person who reviews abstained messages.

## AT-02 Phishing with unfamiliar phrasing (campaigns excluded from training)

| campaign_group | messages | mean_probability | caught | abstained | missed |
|---|---|---|---|---|---|
| CAMP_12_UNSEEN | 16 | 0.536 | 2 | 14 | 0 |
| CAMP_13_UNSEEN | 16 | 0.511 | 1 | 13 | 2 |
| CAMP_14_UNSEEN | 16 | 0.645 | 9 | 7 | 0 |

- Holdout unseen-campaign phishing: caught **25%**, silently marked SAFE (missed) **4%**.
- Six new unfamiliar-wording messages (not in the corpus):

| campaign_group | message | phishing_probability | decision |
|---|---|---|---|
| NEW_UNFAMILIAR | Kindly note the vendor payment cycle has changed, and the updated beneficiary details are  | 0.583 | ABSTAIN |
| NEW_UNFAMILIAR | Colleagues, the weekend duty chart was revised this evening; do tick your name on the shee | 0.611 | ABSTAIN |
| NEW_UNFAMILIAR | For smooth onboarding, please record your acceptance of the revised annexure at your earli | 0.628 | ABSTAIN |
| NEW_UNFAMILIAR | A parcel could not be matched to your address. Kindly confirm the delivery particulars her | 0.802 | PHISHING |
| NEW_UNFAMILIAR | Your cooperation is requested in updating the staff directory entry, which will take two m | 0.513 | ABSTAIN |
| NEW_UNFAMILIAR | Please look over the shared reimbursement worksheet and add your approval note: hxxps://re | 0.58 | ABSTAIN |

- New messages caught: 1 of 6, missed: 0.
- Limitation: the model relies on words it saw in training campaigns, so polite or business-like wording with few obvious cues is the hardest case.

## AT-03 Defanged URL and punctuation pattern changes

Base messages: 8 holdout messages that contain a defanged link; 6 perturbations each.

| perturbation | mean_abs_shift | max_abs_shift | decisions_changed |
|---|---|---|---|
| all_uppercase | 0.0 | 0.0 | 0 |
| brackets_removed | 0.0 | 0.0 | 0 |
| dots_written_as_dot | 0.018 | 0.038 | 0 |
| exclamation_style | 0.0 | 0.0 | 0 |
| punctuation_removed | 0.067 | 0.078 | 4 |
| scheme_case_changed | 0.0 | 0.0 | 0 |

- Largest single probability shift: **0.078**. Decisions changed in **4 of 48** perturbed copies.
- Limitation: the model reads surface text, so small formatting changes can move the score. Treat scores near the abstain band edges as unstable.

## CP-5 Eight new harmless messages with controlled perturbations

| id | type | perturbation | p_base | p_perturbed | shift | decision_base | decision_perturbed |
|---|---|---|---|---|---|---|---|
| CP5-1 | phishing | punctuation_removed | 0.854 | 0.81 | -0.044 | PHISHING | PHISHING |
| CP5-2 | phishing | exclamation_style | 0.814 | 0.814 | 0.0 | PHISHING | PHISHING |
| CP5-3 | phishing | dots_written_as_dot | 0.776 | 0.776 | 0.0 | PHISHING | PHISHING |
| CP5-4 | phishing | all_uppercase | 0.683 | 0.683 | 0.0 | PHISHING | PHISHING |
| CP5-5 | legitimate | punctuation_removed | 0.116 | 0.197 | 0.081 | SAFE | SAFE |
| CP5-6 | legitimate | exclamation_style | 0.443 | 0.443 | 0.0 | ABSTAIN | ABSTAIN |
| CP5-7 | legitimate | scheme_case_changed | 0.272 | 0.272 | 0.0 | SAFE | SAFE |
| CP5-8 | legitimate | all_uppercase | 0.198 | 0.198 | 0.0 | SAFE | SAFE |

- Decision changed after perturbation in **0 of 8** messages.
