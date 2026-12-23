"""
Runs the whole PhishShift pipeline in the correct order and stops at the first error.

    python run_pipeline.py

It also removes stray files that block folder creation (for example a file named
reports/figures or reports/acceptance_tests) and the old misspelled log file.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

# 1. packages
missing = []
for name in ["pandas", "numpy", "sklearn", "matplotlib", "joblib"]:
    try:
        __import__(name)
    except ImportError:
        missing.append(name)
if missing:
    raise SystemExit("Missing packages: " + ", ".join(missing) + "\nRun:  pip install -r requirements.txt")

# 2. folders that must be real folders, not files
for folder in ["reports/figures", "reports/acceptance_tests", "reports", "data/processed", "data/raw", "models", "docs"]:
    if os.path.isfile(folder):
        print("Removing empty file that blocks the folder:", folder)
        os.remove(folder)
    os.makedirs(folder, exist_ok=True)
# README.md and requirements.txt must be files. If they were created as empty folders, remove those folders.
for name in ["README.md", "requirements.txt"]:
    if os.path.isdir(name):
        has_files = any(files for _, _, files in os.walk(name))
        if has_files:
            print("WARNING:", name, "is a folder that contains files. Please check it by hand.")
        else:
            shutil.rmtree(name)
            print("Removed empty folder named", name, "- put the real", name, "file here instead.")
for stale in ["data/sanitaization_log.CSV"]:
    if os.path.exists(stale):
        os.remove(stale)
        print("Removed old file:", stale)

# 3. steps
steps = [
    ("Build corpus", "src/build_corpus.py"),
    ("Sanitize and validate", "src/sanitize_and_validate.py"),
    ("Deduplicate (FR-01)", "src/deduplicate.py"),
    ("Campaign split (FR-03)", "src/split_campaigns.py"),
    ("Train models (FR-02)", "src/train_models.py"),
    ("Evaluate", "src/evaluate.py"),
    ("Acceptance tests", "src/run_acceptance_tests.py"),
]
env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
for i, (title, script) in enumerate(steps, start=1):
    print(f"\n=== Step {i}/{len(steps)}: {title} ({script}) ===")
    result = subprocess.run([sys.executable, script], cwd=ROOT, env=env)
    if result.returncode != 0:
        raise SystemExit(f"\nStopped at step {i} ({script}). Fix the error above, then run this file again.")

print("\nAll steps finished.")
print("Check: reports/results_table.csv, reports/figures/, reports/acceptance_tests/acceptance_summary.md")
print("Open the dashboard with:  streamlit run app/dashboard.py")
