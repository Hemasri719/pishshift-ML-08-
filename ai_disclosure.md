# AI Disclosure Statement (ML-07)

> Edit this so it is true for YOUR project. Keep only statements you can honestly make.

## AI tool used
Claude (Anthropic) chat assistant, used in conversation between 2026-12 and the submission date.

## What the AI helped produce (drafts that I then ran and edited)
- Streamlit dashboard `app/dashboard.py` (layout, theme, scanner, robustness and results pages)
- Pipeline scripts `src/common.py`, `src/split_campaigns.py`, `src/train_models.py`, `src/evaluate.py`,
  `src/run_acceptance_tests.py`, and the safe-handling checks added to `src/sanitize_and_validate.py`
- The corpus generator `src/build_corpus.py` and the wording of the simulated messages
- Drafts of documentation (README, experiment log, disclosure)
- Help with terminal and import errors

## What I did myself
- `<List honestly, for example: ran each script on my laptop, fixed folder problems, chose the project topic, reviewed and tested the outputs, wrote the final report.>`
- `<Parts of the code or messages I rewrote or extended in my own words.>`

## Verification
- I ran the full pipeline on my machine and checked the outputs in `reports/`.  `<tick only if true>`
- I can explain every script, the campaign split, the abstain band and the test results.  `<tick only if true>`

## Limits
Model outputs are decision support only (NFR-03) and are not a guarantee of safety. The corpus is simulated and small.
