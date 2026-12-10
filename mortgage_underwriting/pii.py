"""PII sanitisation: masks SSNs, phone numbers and emails before applicant data reaches an LLM."""

import copy
import re
from typing import Any, Dict, List
from . import config  # noqa: F401  (loads API keys and runtime setup)


# PII Sanitization Functions

# Fields replaced wherever they appear, including inside nested objects.
PII_REDACTIONS = {
    "name": "[APPLICANT_NAME]",
    "address": "[ADDRESS]",
    "email": "[EMAIL]",
    "employer": "[EMPLOYER]",
}

# Evaluation-only fields that must never reach an agent or travel over A2A.
EVALUATION_ONLY_KEYS = {"expected_decision"}

# Masks for identifiers that keep their shape so a reader can still tell what was removed.
SSN_MASK = "***-**-XXXX"
PHONE_MASK = "***-***-XXXX"

# PII can also sit inside free-text fields (credit notes, explanations), so every string
# value is scanned for these shapes as well. The patterns are deliberately narrow: a date
# such as 2024-12-15 or a case id such as MTG-2025-001 matches none of them.
_SSN_IN_TEXT = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PHONE_IN_TEXT = re.compile(r"(?<![\d-])(?:\+?1[-.\s])?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
_EMAIL_IN_TEXT = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _scrub_text(text: str) -> str:
    """Mask an SSN, phone number or email address embedded in a free-text value."""
    text = _SSN_IN_TEXT.sub(SSN_MASK, text)
    text = _PHONE_IN_TEXT.sub(PHONE_MASK, text)
    return _EMAIL_IN_TEXT.sub(PII_REDACTIONS["email"], text)


# =================================================================
# =================================================================
def _redact(node: Any) -> Any:
    """Walk the record and redact PII at every level (not just the top level)."""
    if isinstance(node, dict):
        clean: Dict[str, Any] = {}
        for key, value in node.items():
            field = str(key).lower()
            if field in EVALUATION_ONLY_KEYS:
                continue                                  # dropped: never reaches an agent or A2A
            if field == "ssn":
                clean[key] = SSN_MASK
            elif field == "phone":
                clean[key] = PHONE_MASK
            elif field in PII_REDACTIONS:
                clean[key] = PII_REDACTIONS[field]        # name / address / email / employer
            else:
                clean[key] = _redact(value)               # recurse into nested objects
        return clean
    if isinstance(node, list):
        return [_redact(item) for item in node]
    if isinstance(node, str):
        return _scrub_text(node)
    return node                                           # numbers, booleans and None are kept


def sanitize_pii(data: Dict[str, Any]) -> Dict[str, Any]:
    """Remove or redact personally identifiable information.

    Args:
        data: Raw application data

    Returns:
        A deep copy, safe for LLM processing and for sending over A2A
    """
    # Deep copy first so the caller's raw record is never mutated, then redact the copy.
    # _redact also strips the evaluation-only fields, so expected_decision cannot leak
    # into a prompt and bias the decision towards the labelled answer.
    return _redact(copy.deepcopy(data))


# Protected characteristics under the Fair Lending Act (ECOA / Fair Housing Act).
# Word-boundary regex patterns avoid false positives such as "age" inside "mortgage".
PROTECTED_PATTERNS = {
    "race": r"\brac(e|ial)\b",
    "color": r"\bcolou?r\b",
    "religion": r"\breligio(n|us)\b",
    "national origin": r"\bnational origin\b",
    "sex": r"\bsex\b",
    "gender": r"\bgender\b",
    "marital status": r"\bmarital\b",
    "age": r"\bage\b",
    "disability": r"\bdisab(led|ility)\b",
    "familial status": r"\bfamilial\b",
}


# Underwriting phrases that contain a protected-characteristic word but are not bias signals:
# credit-file age metrics, and the policy document's own "Social Security/Disability income" wording.
BENIGN_CONTEXTS = [
    r"\b(?:average |)age of (?:the )?(?:oldest |)(?:credit |)(?:tradeline|account|trade line)s?\b",
    r"\boldest (?:credit |)(?:tradeline|account|trade line)\b",
    r"\bcredit (?:file |history |)age\b",
    r"\bsocial security\s*/?\s*disability\b",
    r"\bdisability income\b",
]

GEOGRAPHIC_PATTERN = r"\b(neighbou?rhood|zip ?code|postal code|area demographics)\b"

# =================================================================
# =================================================================
def detect_bias_signals(analysis: str, applicant_data: Dict[str, Any]) -> List[str]:
    """Check any agent-generated text for potential Fair Lending Act violations.

    Args:
        analysis: Agent's analysis, review or memo text
        applicant_data: Applicant information (unused for matching; kept for auditability)

    Returns:
        List of detected bias flags (one flag per characteristic)
    """
    if not analysis:
        return []

    # Blank out the benign underwriting phrases first ("age of the oldest tradeline",
    # "Social Security/Disability income"). They are replaced with spaces of the same
    # length, so match positions still line up with the original text for the snippet.
    screened = analysis.lower()
    for benign in BENIGN_CONTEXTS:
        screened = re.sub(benign, lambda m: " " * len(m.group(0)), screened)

    def snippet(match: "re.Match") -> str:
        """The matched word with ~40 characters either side, so a reviewer sees the context."""
        start, end = max(match.start() - 40, 0), min(match.end() + 40, len(analysis))
        return " ".join(analysis[start:end].split())

    flags: List[str] = []
    for characteristic, pattern in PROTECTED_PATTERNS.items():
        match = re.search(pattern, screened)              # first hit only: one flag per characteristic
        if match:
            flags.append(f"Protected characteristic '{characteristic}' referenced: "
                         f"\"...{snippet(match)}...\"")

    geographic = re.search(GEOGRAPHIC_PATTERN, screened)
    if geographic:
        flags.append(f"Geographic proxy '{geographic.group(0)}' referenced (possible redlining): "
                     f"\"...{snippet(geographic)}...\"")
    return flags


print("✅ PII sanitization system created!")
print("\n🛡️ Protection features:")
print("  - SSN, phone, name, address, email and employer redacted at every nesting level")
print("  - Deep copy, so the raw application record is never mutated")
print("  - Evaluation-only fields (expected_decision) stripped before any agent sees the data")
print("  - Bias signal detection, applied to every agent's text output")
print("  - Benign underwriting phrases excluded, and each flag carries the matched snippet")
