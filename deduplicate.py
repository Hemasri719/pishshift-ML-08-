from pathlib import Path
import hashlib
import re
import pandas as pd


def normalize_template(subject: str, body: str, url_feat: str) -> str:
    combined = f"{subject or ''} | {body or ''} | {url_feat or ''}".lower()
    # Replace numbers/IDs/punctuation variants so near-identical templates match cleanly
    combined = re.sub(r"\b\d+\b", "<num>", combined)
    combined = re.sub(r"[^a-z0-9<>\s]", " ", combined)
    combined = " ".join(combined.split())
    return combined


def deduplicate_corpus(
    validated_csv: str = "data/processed/validated_messages.csv",
    dedup_csv: str = "data/processed/deduplicated.csv",
    proof_csv: str = "data/processed/dedup_audit_proof.csv",
) -> pd.DataFrame:
    in_path = Path(validated_csv)
    if not in_path.exists():
        raise FileNotFoundError(f"Validated data not found at {in_path}")

    df = pd.read_csv(in_path)
    initial_count = len(df)

    df["norm_signature"] = df.apply(
        lambda r: normalize_template(
            str(r["subject_or_title"]),
            str(r["body_text"]),
            str(r["sanitized_url_features"]),
        ),
        axis=1,
    )
    df["template_hash"] = df["norm_signature"].apply(
        lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
    )

    kept_mask = ~df.duplicated(subset=["template_hash"], keep="first")
    removed_df = df[~kept_mask].copy()
    dedup_df = df[kept_mask].drop(columns=["norm_signature"]).reset_index(drop=True)

    out_dedup = Path(dedup_csv)
    out_dedup.parent.mkdir(parents=True, exist_ok=True)
    dedup_df.to_csv(out_dedup, index=False)

    proof_df = pd.DataFrame([
        {
            "records_before_dedup": initial_count,
            "near_duplicates_removed": int(len(removed_df)),
            "records_after_dedup": int(len(dedup_df)),
            "unique_template_hashes": int(dedup_df["template_hash"].nunique()),
            "removed_sample_ids": ", ".join(removed_df["message_id"].head(10).tolist()),
        }
    ])
    proof_df.to_csv(proof_csv, index=False)

    print(f"Before dedup: {initial_count} | Removed: {len(removed_df)} | After dedup: {len(dedup_df)}")
    print(f"Saved deduplicated corpus -> {out_dedup} and proof -> {proof_csv}")
    return dedup_df


if __name__ == "__main__":
    deduplicate_corpus()