"""Declarative document-type registry.

To support a new document type, append one DocTypeSpec to DOC_TYPES (keywords + optional
validated patterns). For simple ID cards also register an extractor in
`docparser.extraction.ids.EXTRACTORS`.

tier:
    "simple"  - small ID card: read with RapidOCR / text layer, fields extracted with rules
    "complex" - tables / long layouts: sent to the native engine (DocVortex) or GLM-OCR
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from docparser.extraction.validators import (
    EPIC_RE, PAN_RE, is_valid_aadhaar,
)

TIER_SIMPLE = "simple"
TIER_COMPLEX = "complex"


@dataclass
class PatternRule:
    name: str
    regex: "re.Pattern[str]"
    weight: float
    validator: Optional[Callable[[str], bool]] = None


@dataclass
class DocTypeSpec:
    doc_type: str
    label: str
    tier: str
    # (alternatives separated by '|', weight). Each rule fires at most once.
    keywords: List[Tuple[str, float]] = field(default_factory=list)
    patterns: List[PatternRule] = field(default_factory=list)


# (?!\s?\d{4}\b) stops the first 12 digits of a 16-digit VID being read as an Aadhaar number.
AADHAAR_NUM_RE = re.compile(r"(?<!\d)([2-9]\d{3}\s?\d{4}\s?\d{4})(?!\s?\d{4}\b)(?!\d)")
AADHAAR_MASKED_RE = re.compile(r"(?<![A-Za-z0-9])[Xx*]{4}\s?[Xx*]{4}\s?\d{4}(?!\d)")
IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")

DOC_TYPES: List[DocTypeSpec] = [
    DocTypeSpec(
        "aadhaar", "Aadhaar Card", TIER_SIMPLE,
        keywords=[
            ("aadhaar|aadhar|adhaar", 0.30),
            ("unique identification authority of india|uidai", 0.30),
            ("आधार", 0.30),
            ("mera aadhaar meri pehchaan", 0.15),
            ("government of india|govt of india|भारत सरकार", 0.08),
            ("virtual id|vid", 0.08),
            ("enrolment no|enrollment no", 0.10),
            ("dob|date of birth|year of birth|जन्म", 0.08),
            ("male|female|पुरुष|महिला", 0.05),
        ],
        patterns=[
            PatternRule("aadhaar_number", AADHAAR_NUM_RE, 0.60, is_valid_aadhaar),
            PatternRule("aadhaar_masked", AADHAAR_MASKED_RE, 0.35),
        ],
    ),
    DocTypeSpec(
        "pan", "PAN Card", TIER_SIMPLE,
        keywords=[
            ("income tax department|आयकर विभाग", 0.30),
            ("permanent account number|स्थायी लेखा संख्या", 0.30),
            ("govt of india|government of india|भारत सरकार", 0.08),
            ("father's name|father name|पिता का नाम", 0.10),
            ("date of birth|जन्म की तारीख", 0.06),
            ("signature|हस्ताक्षर", 0.04),
        ],
        patterns=[PatternRule("pan_number", PAN_RE, 0.55)],
    ),
    DocTypeSpec(
        "voter_id", "Voter ID (EPIC)", TIER_SIMPLE,
        keywords=[
            ("election commission of india|भारत निर्वाचन आयोग", 0.35),
            ("electors photo identity card|elector photo identity card|निर्वाचक फोटो पहचान पत्र", 0.30),
            ("epic no|epic number|epic", 0.12),
            ("electors name|elector name|elector", 0.10),
            ("voter", 0.10),
            ("husband's name|father's name|mother's name|relation name", 0.06),
            ("assembly constituency|constituency", 0.08),
        ],
        patterns=[PatternRule("epic_number", EPIC_RE, 0.50)],
    ),
    DocTypeSpec(
        "bank_statement", "Bank Statement", TIER_COMPLEX,
        keywords=[
            ("statement of account|account statement|bank statement", 0.30),
            ("opening balance|closing balance|balance brought forward", 0.15),
            ("withdrawal|withdrawals|debit", 0.10),
            ("deposit|deposits|credit", 0.08),
            ("narration|particulars", 0.12),
            ("ifsc|micr", 0.10),
            ("value date|txn date|transaction date|tran date|post date", 0.15),
            ("cheque|chq|ref no|reference no", 0.08),
            ("account number|account no|a/c no", 0.10),
            ("statement period|from date|to date", 0.10),
            ("balance", 0.08),
            ("customer id|cif", 0.06),
            ("upi|neft|imps|rtgs", 0.08),
        ],
        patterns=[PatternRule("ifsc", IFSC_RE, 0.10)],
    ),
    DocTypeSpec(
        "salary_slip", "Salary Slip", TIER_COMPLEX,
        keywords=[
            ("salary slip|payslip|pay slip|salary statement|pay advice|payroll", 0.45),
            ("earnings", 0.12),
            ("deductions", 0.12),
            ("net pay|net salary|net amount payable|take home", 0.15),
            ("gross salary|gross earnings|gross pay|total earnings", 0.10),
            ("basic pay|basic salary|basic", 0.08),
            ("house rent allowance|hra", 0.08),
            ("provident fund|epf|pf", 0.08),
            ("professional tax|esi|tds", 0.06),
            ("employee id|employee code|emp id|employee no|employee name", 0.12),
            ("designation|department", 0.08),
            ("pay period|salary month|month of salary|for the month", 0.10),
            ("ctc|uan", 0.05),
        ],
    ),
]

SPEC_BY_TYPE = {s.doc_type: s for s in DOC_TYPES}
