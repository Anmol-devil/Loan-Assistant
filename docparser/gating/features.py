"""Text features that separate a *document* (ID card, statement, slip, invoice, form, certificate, letter,
agreement) from *prose* (article, essay, chapter summary, blog, news, story).

Pure Python, no models: microseconds per page. Every feature is a plain number so the scorer can explain itself.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict

STOPWORDS = frozenset("""the of and to a in is that it for as with was on be by this are at from or an have not but they his her
which you were has had we their been one all would there what so if can will more when who no out up about into than them
could other these then some only its also such may our your he she i my me us do does did am being those where while
after before between during over under because since however""".split())

# words/phrases that appear in prose about a subject, not in records (lower-case)
NARRATIVE_RX = re.compile(
    r"\b(chapter|in this chapter|this chapter|summary of|in summary|in conclusion|to conclude|conclusion|moreover|furthermore|"
    r"nevertheless|nonetheless|consequently|in addition|on the other hand|for instance|for example|in other words|"
    r"the author|this article|this essay|this post|in this article|the narrator|the protagonist|the story|the novel|"
    r"readers?|scholars?|historians?|researchers?|according to|it is (important|worth|widely)|in recent years|"
    r"throughout history|key takeaways?|let us|we will (explore|discuss|look)|you (will|can|should|might)|"
    r"once upon|he said|she said|they said|told reporters|said on|announced on|literature review|abstract|"
    r"this paper|the study|this study|theme|themes|plot|character|characters|argues|argued|explains|explained|"
    r"describes|discusses|explores|highlights|emphasi[sz]es)\b", re.I)
PRONOUN_RX = re.compile(r"\b(he|she|they|his|her|him|them|i|we|our|my|you|your)\b", re.I)
HEADING_RX = re.compile(r"^\s*(chapter\s+[\dIVXLC]+\b.*|summary|abstract|introduction|conclusion|overview|references|"
                        r"bibliography|key takeaways?|table of contents|background|discussion|epilogue|prologue)\s*:?\s*$", re.I)

# vocabulary that marks records / official paperwork (lower-case, matched as whole words or phrases)
OFFICIAL_TERMS = [
    "account", "a/c", "ifsc", "branch", "balance", "debit", "credit", "withdrawal", "deposit", "transaction", "narration",
    "statement of account", "opening balance", "closing balance", "cheque", "neft", "rtgs", "upi", "micr", "customer id",
    "invoice", "bill", "receipt", "gstin", "gst", "hsn", "qty", "quantity", "rate", "amount", "total", "subtotal", "tax",
    "cgst", "sgst", "igst", "due date", "payable", "paid", "payment", "order no", "po number", "bill to", "ship to",
    "salary", "payslip", "pay slip", "basic", "hra", "allowance", "deduction", "deductions", "earnings", "gross", "net pay",
    "provident fund", "pf", "esi", "professional tax", "tds", "employee", "employee id", "designation", "department", "uan",
    "aadhaar", "aadhar", "uidai", "pan", "permanent account number", "epic", "elector", "election commission", "voter",
    "date of birth", "dob", "gender", "male", "female", "father", "husband", "address", "pincode", "signature", "photo",
    "government of india", "income tax", "passport", "driving licence", "license", "valid", "issued", "issue date",
    "expiry", "certificate", "certify", "certified", "hereby", "this is to certify", "to whom it may concern",
    "dear sir", "dear madam", "yours faithfully", "yours sincerely", "sincerely", "subject", "ref", "reference no",
    "application", "applicant", "form", "declaration", "undersigned", "authorised signatory", "authorized signatory",
    "agreement", "whereas", "party", "parties", "lessor", "lessee", "landlord", "tenant", "witness", "clause", "terms and conditions",
    "rent", "deposit", "tenure", "notice period", "joining", "offer", "ctc", "annexure", "schedule", "acknowledgement",
    "assessment year", "financial year", "return", "refund", "policy", "premium", "insured", "nominee", "sum assured",
    "marks", "roll no", "grade", "semester", "enrolment", "registration", "serial no", "page", "period", "customer",
    "mobile", "email", "phone", "contact", "name", "no", "number", "date", "sl", "sr",
]
_TERM_RX = re.compile(r"(?<![\w])(" + "|".join(sorted((re.escape(t) for t in OFFICIAL_TERMS), key=len, reverse=True)) + r")(?![\w])", re.I)

_DATE_RX = re.compile(r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}|\d{1,2}[ -](jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[ -,]*\d{2,4})\b", re.I)
_AMOUNT_RX = re.compile(r"(?:₹|rs\.?|inr|\$)\s?\d[\d,]*(?:\.\d{1,2})?|\b\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?\b|\b\d+\.\d{2}\b", re.I)
_IDTOKEN_RX = re.compile(r"\b(?=[A-Z0-9/-]*\d)(?=[A-Z0-9/-]*[A-Z])[A-Z0-9/-]{6,}\b|\b\d{6,}\b|\b\d{4}\s\d{4}\s\d{4}\b")
_KV_RX = re.compile(r"^\s*[^\W\d_][\w ./&()'\-]{0,38}?\s*(:|\s-\s|\t|\s\|)\s*\S")
_SENT_RX = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_NUMBERED_RX = re.compile(r"^\s*(\d+(\.\d+)*[.)]|\(\s?[a-zA-Z0-9]{1,3}\s?\)|clause\s+\d+)\s+\S", re.I)


@dataclass
class Features:
    words: int = 0
    lines: int = 0
    latin_tokens: int = 0
    avg_line_words: float = 0.0
    long_line_word_share: float = 0.0     # share of words that sit in lines of >= 11 words (wrapped paragraphs)
    kv_ratio: float = 0.0                 # "Label: value" lines / lines
    table_ratio: float = 0.0              # table-like lines (pipes, tabs, wide gaps, many numbers) / lines
    numeric_ratio: float = 0.0            # tokens containing digits / tokens
    fielded_rate: float = 0.0             # (dates + amounts + id-like tokens) per 100 words
    vocab_rate: float = 0.0               # official-vocabulary hits per 100 words
    vocab_distinct: int = 0
    numbered_ratio: float = 0.0           # numbered/lettered clause lines / lines
    sentences: int = 0                    # period-terminated sentences
    avg_sentence_words: float = 0.0
    stopword_ratio: float = 0.0           # stop-words / latin tokens
    narrative_rate: float = 0.0           # essay/story/news markers per 100 words
    pronoun_rate: float = 0.0             # he/she/they/we/you per 100 words
    headings: int = 0                     # "Chapter 3", "Summary", "Introduction" ... lines

    def to_dict(self) -> Dict[str, float]:
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(self).items()}


def extract_features(text: str) -> Features:
    f = Features()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return f
    tokens = re.findall(r"\w+", text, flags=re.UNICODE)
    f.words, f.lines = len(tokens), len(lines)
    latin = re.findall(r"[A-Za-z']+", text.lower())
    f.latin_tokens = len(latin)
    per_line = [len(re.findall(r"\w+", ln, flags=re.UNICODE)) for ln in lines]
    f.avg_line_words = sum(per_line) / len(lines)
    f.long_line_word_share = sum(n for n in per_line if n >= 11) / max(f.words, 1)

    kv = table = numbered = 0
    for ln, n in zip(lines, per_line):
        is_table = (ln.count("|") >= 2 or "\t" in ln or len(re.findall(r"\S\s{3,}\S", ln)) >= 2
                    or (n >= 4 and sum(t.isdigit() or bool(re.fullmatch(r"[\d,.]+", t)) for t in ln.split()) >= max(2, n // 2)))
        if is_table:
            table += 1
        elif n <= 14 and _KV_RX.match(ln):
            kv += 1
        if _NUMBERED_RX.match(ln):
            numbered += 1
        if HEADING_RX.match(ln):
            f.headings += 1
    f.kv_ratio, f.table_ratio, f.numbered_ratio = kv / len(lines), table / len(lines), numbered / len(lines)

    w = max(f.words, 1)
    f.numeric_ratio = sum(any(c.isdigit() for c in t) for t in tokens) / w
    f.fielded_rate = 100.0 * (len(_DATE_RX.findall(text)) + len(_AMOUNT_RX.findall(text)) + len(_IDTOKEN_RX.findall(text))) / w
    hits = [m.group(1).lower() for m in _TERM_RX.finditer(text)]
    f.vocab_rate, f.vocab_distinct = 100.0 * len(hits) / w, len(set(hits))
    f.narrative_rate = 100.0 * len(NARRATIVE_RX.findall(text)) / w
    f.pronoun_rate = 100.0 * len(PRONOUN_RX.findall(text)) / w
    if f.latin_tokens:
        f.stopword_ratio = sum(t in STOPWORDS for t in latin) / f.latin_tokens

    flat = " ".join(lines)
    sents = [s for s in _SENT_RX.split(flat) if re.search(r"[.!?][\"')\]]*$", s.strip())]
    f.sentences = len(sents)
    if sents:
        f.avg_sentence_words = sum(len(re.findall(r"\w+", s, flags=re.UNICODE)) for s in sents) / len(sents)
    return f
