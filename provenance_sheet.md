# Corpus Provenance Sheet - ML07_SIM_CORPUS_01

| Item | Value |
|------|-------|
| Source id | ML07_SIM_CORPUS_01 |
| Type | Locally authored simulated phishing and legitimate messages (SRS section 5: "locally authored benign/phishing simulations") |
| Created by | `src/build_corpus.py` (random seed 7), run by `<student / team name, Team 04>` |
| AI assistance | The generator code and message wording were drafted with an AI assistant and then run and reviewed by the student (see `docs/ai_disclosure.md`) |
| Licence / permission | Educational use; no third-party text is copied; no real brands, people, phone numbers, emails or attachments |
| Links | Defanged (`hxxp`, `[.]`), reserved `.example` domains, never fetched |
| Size | 28 campaign groups x 16 messages = 448 messages after deduplication (463 generated, 15 deliberate near-duplicates removed) |
| Classes | 224 phishing, 224 legitimate (14 + 14 campaigns) |
| Fields | message_id, channel, subject_or_title, body_text, sanitized_url_features, sender_domain_type, label, campaign_group, collected_date |
| Held-out campaigns | Groups named `*_UNSEEN` (unfamiliar wording) are always in the test set |
| Cleaning log | `data/sanitization_log.csv` |
| Deduplication proof | `data/processed/dedup_audit_proof.csv` |
| Manifest | `data/manifest.csv` |

## Known limits of the data
Each campaign is built from four core sentences combined with neutral greetings and closings, so the wording variety is limited.
Add your own hand-written messages or a legally licensed public corpus (with its licence statement) to widen it.
