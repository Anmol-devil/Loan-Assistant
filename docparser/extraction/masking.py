"""Masking of sensitive identifiers for display (the files on disk keep the full values)."""
from __future__ import annotations

SENSITIVE_FIELDS = {"aadhaar_number", "vid", "pan_number", "epic_number", "mobile", "account_number"}


def mask_value(field: str, value: str) -> str:
    if field not in SENSITIVE_FIELDS or not value:
        return value
    v = str(value)
    if field == "aadhaar_number" or field == "vid":
        return "".join("X" if c.isdigit() else c for c in v[:-4]) + v[-4:]
    if field == "pan_number" and len(v) == 10:
        return v[:2] + "******" + v[-2:]
    if field == "epic_number" and len(v) >= 6:
        return v[:2] + "*" * (len(v) - 5) + v[-3:]
    keep = 3 if len(v) > 6 else 0
    return "*" * (len(v) - keep) + (v[-keep:] if keep else "")
