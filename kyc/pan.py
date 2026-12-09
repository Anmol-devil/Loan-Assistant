import os
import re

from forensics.image_forensics import verify_kyc_portrait_is_human
from kyc.kyc_utils import _split_concatenated_indian_name

PAN_ENTITY_MAP = {
    "P": "Individual (P)",
    "C": "Company (C)",
    "H": "Hindu Undivided Family - HUF (H)",
    "F": "Partnership Firm / LLP (F)",
    "A": "Association of Persons - AOP (A)",
    "T": "Trust (T)",
    "B": "Body of Individuals - BOI (B)",
    "L": "Local Authority (L)",
    "J": "Artificial Juridical Person (J)",
    "G": "Government Agency (G)",
}


def _heal_and_extract_pan(text: str) -> str | None:
    if not text:
        return None
    up = text.upper()
    m_exact = re.search(r"\b([A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z])\b", up)
    if m_exact:
        return m_exact.group(1)
    m_std = re.search(r"\b([A-Z]{5}\d{4}[A-Z])\b", up)
    if m_std:
        return m_std.group(1)

    letter_fix = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"})
    digit_fix = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6"})
    candidates = list(re.findall(r"\b[A-Z0-9]{10}\b", up))
    for m_sp in re.finditer(r"\b([A-Z0-9]{5})\s+([A-Z0-9]{4})\s*([A-Z0-9])\b", up):
        candidates.append(f"{m_sp.group(1)}{m_sp.group(2)}{m_sp.group(3)}")

    for tok in candidates:
        if len(tok) != 10 or sum(1 for c in tok if c.isdigit()) >= 7:
            continue
        first5 = tok[:5].translate(letter_fix)
        mid4 = tok[5:9].translate(digit_fix)
        last1 = tok[9].translate(letter_fix)
        if first5.isalpha() and mid4.isdigit() and last1.isalpha() and first5[3] in "PCHFATBLJG":
            return f"{first5}{mid4}{last1}"
    return None


def _verify_pan_card_document(full_text: str, filename: str = "", file_path: str = "") -> dict:
    txt = full_text or ""
    pan_no = _heal_and_extract_pan(txt)
    holder_name = None
    father_name = None
    dob_str = None

    m_dob = re.search(r"\b(0?[1-9]|[12]\d|3[01])[-/\.](0?[1-9]|1[0-2])[-/\.](\d{4})\b", txt)
    if m_dob:
        dob_str = m_dob.group(0)

    raw_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    header_anchor_idx = -1
    top_scan_limit = min(len(raw_lines), max(8, len(raw_lines) // 2))
    for idx in range(top_scan_limit):
        low_l = raw_lines[idx].lower()
        if any(b in low_l for b in ("services unit", "return to", "lost", "nsdl", "protean", "utiitsl")):
            continue
        if any(
            h_k in low_l
            for h_k in ("income tax", "incometax", "govt. of india", "govt of india", "government of india", "department")
        ):
            header_anchor_idx = idx

    candidate_lines = raw_lines[header_anchor_idx + 1 :] if header_anchor_idx >= 0 else raw_lines
    bad_pan_phrases = (
        "income tax", "incometax", "department", "govt", "government", "india",
        "permanent account", "account number", "number card", "signature",
        "date of birth", "month", "year", "जन्म", "आयकर", "विभाग", "भारत", "सरकार",
        "स्थायी", "लेखा", "संख्या", "हस्ताक्षर",
        "please", "inform", "return", "lost", "found", "if this", "this card",
        "nsdl", "protean", "utiitsl", "services", "service", "unit", "helpline",
        "website", "www", "http", "email", "toll", "free", "call", "visit",
        "digitally", "signed", "valid", "proof", "identity", "address", "note",
        "important", "cut along", "dotted", "property", "taxpayer", "details",
    )
    non_name_words = {
        "as", "on", "of", "the", "for", "with", "from", "this", "that", "your",
        "details", "detail", "please", "inform", "return", "lost", "found",
        "card", "number", "date", "birth", "name", "father", "fathers", "sign",
        "signature", "male", "female", "valid", "issued", "updated", "printed",
    }
    back_card_markers = (
        "please inform", "return to", "if this card", "lost/found", "lost / found",
        "pan services unit", "nsdl", "protean", "utiitsl", "cut along",
    )

    def _clean_pan_person_line(s: str) -> str | None:
        cleaned_s = _split_concatenated_indian_name(s)
        if len(cleaned_s) < 4 or len(cleaned_s) > 45:
            return None
        low = cleaned_s.lower()
        if any(b in low for b in bad_pan_phrases):
            return None
        words = [w.strip(".") for w in cleaned_s.split() if w.strip(".")]
        if not words or max(len(w) for w in words) < 3:
            return None
        if set(w.lower() for w in words) & non_name_words:
            return None
        if sum(1 for ch in low if ch in "aeiouy") == 0:
            return None
        if len(words) >= 2 and len(set(w.lower() for w in words)) == 1:
            return None
        if sum(1 for w in words if len(w) == 1) >= 3:
            return None
        if _heal_and_extract_pan(cleaned_s):
            return None
        if len(words) == 1 and len(words[0]) <= 5:
            vowels = sum(1 for ch in words[0].lower() if ch in "aeiou")
            if vowels <= 1 or re.search(r"(.)\1", words[0].lower()):
                return None
        return cleaned_s

    father_label_idx = None
    for idx, ln in enumerate(candidate_lines):
        low_l = ln.lower()
        if "father" in low_l or "पिता" in low_l:
            if father_label_idx is None:
                father_label_idx = idx
            after_f = re.sub(
                r"^.*?(?:father'?s?\s*name|पिता\s*का\s*नाम|father|पिता)\s*[:/\-\|]*\s*",
                "",
                ln,
                flags=re.I,
            ).strip()
            if after_f and not father_name:
                cand_f = _clean_pan_person_line(after_f)
                if cand_f and cand_f != holder_name:
                    father_name = cand_f
            if not father_name and idx + 1 < len(candidate_lines):
                for k in range(idx + 1, min(len(candidate_lines), idx + 5)):
                    nxt_low = candidate_lines[k].lower()
                    if (
                        (dob_str and dob_str in candidate_lines[k])
                        or "date of birth" in nxt_low
                        or "signature" in nxt_low
                        or any(m in nxt_low for m in back_card_markers)
                    ):
                        break
                    cand_f = _clean_pan_person_line(candidate_lines[k])
                    if cand_f and cand_f != holder_name:
                        father_name = cand_f
                        break
        elif (re.search(r"\bname\b", low_l) or "नाम" in low_l) and "father" not in low_l and "पिता" not in low_l:
            after_n = re.sub(r"^.*?(?:\bname\b|नाम)\s*[:/\-\|]*\s*", "", ln, flags=re.I).strip()
            if after_n and not holder_name:
                cand_h = _clean_pan_person_line(after_n)
                if cand_h:
                    holder_name = cand_h
            if not holder_name and idx + 1 < len(candidate_lines):
                for k in range(idx + 1, min(len(candidate_lines), idx + 5)):
                    nxt_low = candidate_lines[k].lower()
                    if "father" in nxt_low or "पिता" in nxt_low:
                        break
                    cand_h = _clean_pan_person_line(candidate_lines[k])
                    if cand_h:
                        holder_name = cand_h
                        break

    if not holder_name and father_label_idx is not None:
        for k in range(father_label_idx - 1, max(-1, father_label_idx - 5), -1):
            prev_ln = candidate_lines[k]
            prev_low = prev_ln.lower()
            if (pan_no and pan_no in prev_ln.upper()) or "permanent account" in prev_low:
                break
            if any(lbl in prev_low for lbl in ("name", "नाम", "income tax", "govt", "government")):
                continue
            cand_h = _clean_pan_person_line(prev_ln)
            if cand_h and cand_h != father_name:
                holder_name = cand_h
                break

    if not holder_name:
        person_candidates = []
        for ln in candidate_lines:
            low_l = ln.lower()
            if (
                (dob_str and dob_str in ln)
                or "date of birth" in low_l
                or "signature" in low_l
                or any(m in low_l for m in back_card_markers)
            ):
                break
            if "permanent account" in low_l or (pan_no and pan_no in ln.upper()):
                continue
            if any(k in low_l for k in ("father", "पिता", "name", "नाम", "dob", "birth")):
                continue
            cand = _clean_pan_person_line(ln)
            if cand and cand != father_name and cand not in person_candidates:
                person_candidates.append(cand)

        if person_candidates:
            if pan_no and len(pan_no) == 10 and pan_no[3] == "P" and len(person_candidates) > 1:
                matched_5th = [c for c in person_candidates if c.split()[-1][0].upper() == pan_no[4]]
                holder_name = matched_5th[0] if matched_5th else person_candidates[0]
            else:
                holder_name = person_candidates[0]
            if not father_name and len(person_candidates) >= 2:
                for c in person_candidates:
                    if c != holder_name:
                        father_name = c
                        break

    if not holder_name and filename:
        stem = os.path.splitext(os.path.basename(filename))[0]
        m_fn = re.search(r"(?:pan\s*card\s*(?:of|for|\-|\_)?\s*)([A-Za-z][A-Za-z\s]{2,30})", stem, re.I)
        if m_fn:
            holder_name = m_fn.group(1).strip().title()

    pan_ok = bool(pan_no and len(pan_no) == 10)
    entity_char = pan_no[3] if pan_ok else None
    entity_ok = bool(entity_char and entity_char in PAN_ENTITY_MAP)
    entity_label = PAN_ENTITY_MAP.get(entity_char or "", "Unknown Entity")

    # Non-blocking advisory check for Individual PAN 5th character vs surname initial
    pan_surname_match = None
    pan_surname_advisory = None
    if pan_ok and entity_char == "P" and holder_name and holder_name != "Unknown Holder":
        name_tokens = [w for w in re.sub(r"[^A-Za-z\s]", " ", holder_name).split() if len(w) >= 2]
        if len(name_tokens) >= 2:
            pan_surname_match = name_tokens[-1][0].upper() == pan_no[4]
            if not pan_surname_match:
                pan_surname_advisory = (
                    f"Advisory: PAN 5th character '{pan_no[4]}' does not match surname initial "
                    f"'{name_tokens[-1][0].upper()}' of '{holder_name}'."
                )

    portrait_res = verify_kyc_portrait_is_human(file_path, doc_type="PAN_CARD")

    issues = []
    detailed_issues = []

    if not pan_ok:
        msg = "PAN Card Warning: Valid 10-character PAN number (AAAAA9999A) could not be clearly read from the document."
        issues.append(msg)
        detailed_issues.append({"page": 1, "bbox": None, "text": msg})
    elif not entity_ok:
        msg = f"PAN Entity Warning: 4th character '{entity_char}' is not a valid Indian PAN entity status code."
        issues.append(msg)
        detailed_issues.append({"page": 1, "bbox": None, "text": msg})

    if portrait_res.get("kyc_logic_flag"):
        issues.append(portrait_res["kyc_logic_flag"])
        detailed_issues.append({"page": 1, "bbox": None, "text": portrait_res["kyc_logic_flag"]})

    return {
        "document_type": "PAN_CARD",
        "status": "REVIEW_REQUIRED" if issues else "NO_MISMATCH_FOUND",
        "pan_number": pan_no,
        "legal_name": holder_name or "Unknown Holder",
        "father_name": father_name,
        "date_of_birth": dob_str,
        "entity_category": entity_label,
        "pan_surname_initial_match": pan_surname_match,
        "pan_surname_advisory": pan_surname_advisory,
        "portrait_verification": portrait_res.get("portrait_verdict", "Genuine Human Photograph Verified"),
        "portrait_anomaly_flag": portrait_res.get("anomaly_flag"),
        "forensic_pixel_flag": portrait_res.get("forensic_pixel_flag"),
        "portrait_base64": portrait_res.get("portrait_base64"),
        "image_blur_warning": portrait_res.get("image_blur_warning"),
        "audit_coverage": {
            "pan_number_extracted": "PASSED" if pan_ok else "FAILED",
            "individual_entity_code_verified": ("PASSED" if entity_ok else "FAILED") if pan_ok else "NOT_RUN",
            "human_portrait_verified": portrait_res.get("portrait_status", "PASSED"),
        },
        "issues": issues,
        "detailed_issues": detailed_issues,
    }


verify_pan_card = _verify_pan_card_document