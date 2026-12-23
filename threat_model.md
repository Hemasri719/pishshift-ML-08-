# Threat Model - PhishShift Message Risk Scanner (ML-07)

Scope: an educational triage tool that scores simulated emails / SMS. It is not a mail filter and makes no live decisions.

## Assets
- The student corpus (`data/`), the trained model (`models/`) and the reports (`reports/`).
- The people using the dashboard, who may trust its output.

## Threats and controls
| ID | Threat | Impact | Control in this project | Evidence |
|----|--------|--------|--------------------------|----------|
| T-01 | A link in a message is opened or fetched by accident | Malware or credential theft | Links are defanged (`hxxp`, `[.]`) on reserved `.example` domains; no code fetches or opens links (NFR-01); `sanitize_and_validate.py` stops if a live `http(s)` link is found | `data/sanitization_log.csv` |
| T-02 | Real personal data enters the corpus | Privacy harm | Only simulated messages; the sanitize step scans for email, phone and ID-like numbers and stops if found (NFR-02) | `data/sanitization_log.csv`, `data/manifest.csv` |
| T-03 | Near-identical templates appear in train and test | Over-optimistic results | Near-duplicate removal before the split (FR-01) and whole campaigns kept on one side only (FR-03) | `data/processed/dedup_audit_proof.csv`, `reports/split_summary.csv` |
| T-04 | An attacker rewords a message to avoid detection | Missed phishing | Model is tested on unseen campaigns and perturbed text (AT-02, AT-03, CP-5); uncertain scores are sent to manual review (FR-04) | `reports/acceptance_tests/` |
| T-05 | Legitimate urgent messages are flagged | Users ignore real notices | False-positive rate measured on legitimate urgent messages (FR-05, AT-01) | `reports/results_table.csv` |
| T-06 | Users over-trust the score | Wrong decisions | Every result states that it is decision support, not a guarantee of safety (NFR-03); abstain option | dashboard Scanner / Safety pages |
| T-07 | The phishing wording is reused for real attacks | Misuse | Messages are generic simulations with no real brands or targets; links point to non-routable `.example` names; project is for education only | `docs/provenance_sheet.md` |
| T-08 | Hidden shortcut features inflate accuracy | Misleading evaluation | The models use message text only; the sender-domain-type column is not a perfect label signal (some phishing from compromised internal / partner accounts) | `src/build_corpus.py`, `docs/experiment_log.md` |

## Residual risks
The corpus is small and simulated, so real-world performance can be lower. Scores close to the abstain band can change with small wording changes.
