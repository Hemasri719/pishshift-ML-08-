# Definition and Requirement Traceability (T1) - ML-07 PhishShift

## Use case
A security-awareness trainer or helpdesk analyst pastes a simulated email or SMS and gets a risk score, a decision and the reasons,
without opening any link.

## Target and output
- Target: `label` = 1 for a phishing simulation, 0 for a legitimate message.
- Output: phishing probability (shown as 0-100), decision `SAFE` (< 0.35), `ABSTAIN` (0.35 to 0.65, send to human review) or `PHISHING` (> 0.65), and a list of risk cues.

## Decision user
The analyst or trainer. The tool supports the decision; it does not block or delete anything.

## Exclusions
No clicking, fetching or executing links; no attachments; no real credentials, mailbox data or personal information;
no use as a live mail filter.

## Requirement-to-test mapping
| Requirement | Implemented in | Evidence |
|-------------|----------------|----------|
| FR-01 Deduplicate before split | `src/deduplicate.py` | `data/processed/dedup_audit_proof.csv` |
| FR-02 Compare rules, TF-IDF linear model, third model | `src/train_models.py`, `src/evaluate.py` | `reports/results_table.csv` |
| FR-03 Campaign-separated holdout | `src/split_campaigns.py` | `reports/split_summary.csv`, `reports/campaign_breakdown.csv` |
| FR-04 Abstain and safe explanation | dashboard Scanner page, `src/common.py` | `reports/acceptance_tests/` and dashboard screenshots |
| FR-05 False positives on legitimate urgent messages, drift | `src/evaluate.py`, `src/run_acceptance_tests.py` | `FPR_urgent_legitimate` column, `AT-03_results.csv` |
| NFR-01 Never open suspicious content | `src/sanitize_and_validate.py`, dashboard defang view | `data/sanitization_log.csv` |
| NFR-02 No real credentials or personal data | corpus generator + PII scan | `data/sanitization_log.csv` |
| NFR-03 Decision support, not a guarantee | dashboard Scanner and Safety pages | dashboard screenshots |
| AT-01 Legitimate password-reset notice | `src/run_acceptance_tests.py` | `reports/acceptance_tests/AT-01_results.csv` |
| AT-02 Unfamiliar phrasing on an excluded campaign | `src/run_acceptance_tests.py` | `AT-02_results.csv` |
| AT-03 Defanged URL / punctuation changes | `src/run_acceptance_tests.py` | `AT-03_results.csv` |
| CP-5 Eight new messages with perturbations | `src/run_acceptance_tests.py` | `CP-5_results.csv` |
| Section 8 mentor-assigned data | `src/evaluate_external.py` | `reports/external_eval/summary.md` |
