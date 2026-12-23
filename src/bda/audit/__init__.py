"""E1 audits of a source sample: script, duplicates, PII, benchmark contamination and translationese signals."""

# raised when a measure's definition changes, so that a resumed run audits the finished samples again
# 2: the Aadhaar pattern starts 2-9; the lexical window counts words, not whitespace tokens
AUDIT_VERSION = 2
# what an entry measured under version 1 (it records no version) means differently
OLDER_DEFINITIONS = (
    "Aadhaar counts allow any first digit, and the type-token and entropy window stopped on whitespace tokens "
    "(94,140 to 100,000 words)"
)


def older_definitions(audit: dict) -> bool:
    """Whether a measured entry was produced before the current definitions."""
    return "not sampled" not in audit and audit.get("audit_version", 1) < AUDIT_VERSION
