import re
from typing import Dict, List


URGENCY_PATTERNS = [
    r"\burgent\b",
    r"\bimmediately\b",
    r"\bwithin\s+\d+\s+hours?\b",
    r"\bbefore\s+\d+\s*(?:am|pm)\b",
    r"\btoday\b",
    r"\bexpires?\b",
    r"\bdeadline\b",
    r"\bcutoff\b",
]

CREDENTIAL_ACTION_PATTERNS = [
    r"\bcredentials?\b",
    r"\bsign\s*in\b",
    r"\blog\s*in\b",
    r"\bauthenticate\b",
    r"\bverify\b",
    r"\bre-?validate\b",
    r"\bmfa\b",
    r"\botp\b",
    r"\bpassword\b",
]

FINANCIAL_OR_ACTION_PATTERNS = [
    r"\bfee\b",
    r"\bpayment\b",
    r"\bclearance\b",
    r"\binvoice\b",
    r"\bremittance\b",
    r"\btax\b",
    r"\bpayroll\b",
    r"\bsettlement\b",
    r"\baccount\b",
]


def score_message_rules(
    subject: str,
    body: str,
    url_feature: str,
    sender_domain_type: str,
) -> Dict:
    combined = f"{subject or ''} {body or ''}".lower()
    url_lower = str(url_feature or "").lower()
    dom_lower = str(sender_domain_type or "").lower()

    score = 0.0
    cues: List[str] = []

    if any(re.search(pat, combined) for pat in URGENCY_PATTERNS):
        score += 0.25
        cues.append("time_or_urgency_language")

    if any(re.search(pat, combined) for pat in CREDENTIAL_ACTION_PATTERNS):
        score += 0.30
        cues.append("auth_or_credential_prompt")

    if any(re.search(pat, combined) for pat in FINANCIAL_OR_ACTION_PATTERNS):
        score += 0.20
        cues.append("financial_or_settlement_reference")

    if dom_lower in {"external_lookalike", "shortener", "free_subdomain", "unknown_external"}:
        score += 0.30
        cues.append(f"non_internal_sender_type:{dom_lower}")
    elif dom_lower == "internal_corporate":
        score -= 0.15

    if "hxxp" in url_lower or "[.]" in url_lower or "short" in url_lower:
        score += 0.20
        cues.append("defanged_or_shortened_link_cue")

    prob_phish = max(0.02, min(0.98, round(score, 4)))
    return {
        "rule_prob_phishing": prob_phish,
        "rule_pred": int(prob_phish >= 0.50),
        "rule_cues": cues,
    }