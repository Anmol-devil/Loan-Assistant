"""Metadata + generator fingerprint -> provenance record and advisory findings.

Two steps because the document type is only known after classification:
  build_provenance()      at admission (no type needed): normalise metadata, categorise the generator, tamper signals
  assess_for_doc_type()   after classification: is this generator plausible for a bank statement / PAN card / ...?
Provenance findings are *advisory*: they flag a document for review, they never block on their own.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from docparser.security.fingerprints import LearnedFingerprints, classify_generator
from docparser.security.models import Finding


def parse_date(s: Optional[str]) -> Optional[datetime]:
    """PDF 'D:YYYYMMDDHHmmSS+05'30'', ISO-8601 (OOXML) and EXIF 'YYYY:MM:DD HH:MM:SS'."""
    if not s:
        return None
    s = str(s).strip()
    m = re.match(r"D?:?(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?", s) if s.startswith("D:") else None
    try:
        if m:
            y, mo, d, h, mi, se = (int(x) if x else dflt for x, dflt in zip(m.groups(), (0, 1, 1, 0, 0, 0)))
            return datetime(y, mo, d, h, mi, se, tzinfo=timezone.utc)
        s2 = re.sub(r"^(\d{4}):(\d{2}):(\d{2})", r"\1-\2-\3", s).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s2)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def build_provenance(kind: str, meta: Dict[str, Any], static: Dict[str, Any], worker_pdf: Optional[Dict[str, Any]],
                     learned: Optional[LearnedFingerprints] = None) -> Dict[str, Any]:
    """kind: pdf | image | office. Returns a JSON-safe dict (also stored in the audit log)."""
    producer = meta.get("producer") or meta.get("xmp_producer") or meta.get("application") or ""
    creator = meta.get("creator") or meta.get("xmp_creator_tool") or ""
    software = meta.get("software") or meta.get("png_software") or ""
    if kind == "office":
        creator = meta.get("application", "")
    fam, cat = classify_generator(producer, creator, software)
    if kind == "image" and cat == "unknown" and (meta.get("make") or meta.get("model")):
        cat, fam = "camera", f"{meta.get('make', '')} {meta.get('model', '')}".strip()
    created = parse_date(meta.get("creationdate") or meta.get("xmp_create_date") or meta.get("created")
                         or meta.get("datetime_original") or meta.get("datetime"))
    modified = parse_date(meta.get("moddate") or meta.get("xmp_modify_date") or meta.get("modified"))
    now = datetime.now(timezone.utc)

    signals: List[str] = []
    pdf_raw = (static or {}).get("pdf") or {}
    eof = pdf_raw.get("eof_count", 0)
    if kind == "pdf" and eof > 1 and not pdf_raw.get("linearized"):
        signals.append(f"incrementally updated {eof - 1} time(s) after first save")
    if cat in ("editor", "image_editor"):
        signals.append(f"produced or last saved by an editing tool ({fam})")
    if created and modified and modified - created > timedelta(days=1):
        signals.append(f"modified {(modified - created).days} day(s) after creation")
    if (created and created > now + timedelta(days=1)) or (modified and modified > now + timedelta(days=1)):
        signals.append("a metadata date lies in the future")
    if meta.get("xmp_history_events", 0) and int(meta["xmp_history_events"]) > 3:
        signals.append(f"XMP edit history with {meta['xmp_history_events']} events")
    if kind == "pdf" and meta.get("producer") and meta.get("creator") and fam and cat == "editor" \
            and classify_generator(meta.get("creator"))[1] in ("report_engine", "office_suite"):
        signals.append("created by one tool, re-saved by an editor")

    sigs = (worker_pdf or {}).get("signatures", []) if worker_pdf else []
    signed = bool(sigs)
    intact = bool(sigs) and all(s.get("covers_whole_file") for s in sigs)
    if signed and not intact:
        signals.append("digitally signed, but the file was modified AFTER signing (signature no longer covers it)")

    prov = {"kind": kind, "producer": producer, "creator": creator, "software": software,
            "generator_family": fam, "generator_category": cat,
            "created": created.isoformat() if created else "", "modified": modified.isoformat() if modified else "",
            "pdf_version": _pdf_version(static), "incremental_updates": max(eof - 1, 0) if kind == "pdf" else 0,
            "signed": signed, "signature_intact": intact, "signers": [s.get("name") for s in sigs if s.get("name")],
            "tamper_signals": signals, "device": f"{meta.get('make', '')} {meta.get('model', '')}".strip(),
            "gps_present": bool(meta.get("gps_present")), "author": meta.get("author") or meta.get("last_modified_by") or "",
            "issuer_match": {}}
    if learned is not None:
        prov["issuer_match"] = learned.match(prov)
    prov["risk"] = _risk(prov)
    return prov


def _pdf_version(static: Dict[str, Any]) -> str:
    return ((static or {}).get("pdf") or {}).get("version", "")


def _risk(p: Dict[str, Any]) -> str:
    n = len(p.get("tamper_signals", []))
    strong = any("AFTER signing" in s for s in p.get("tamper_signals", []))
    return "high" if strong or n >= 3 else "medium" if n >= 1 else "low"


# document-type expectations: categories that are normal / unexpected for the claimed type
_EXPECT = {
    "bank_statement": ({"report_engine", "converter", "scanner", "os_print", "unknown"}, {"office_suite", "editor", "image_editor", "camera"}),
    "salary_slip": ({"report_engine", "converter", "scanner", "os_print", "office_suite", "unknown"}, {"editor", "image_editor"}),
    "aadhaar": ({"report_engine", "scanner", "camera", "converter", "os_print", "unknown"}, {"editor", "image_editor", "office_suite"}),
    "pan": ({"report_engine", "scanner", "camera", "converter", "os_print", "unknown"}, {"editor", "image_editor", "office_suite"}),
    "voter_id": ({"report_engine", "scanner", "camera", "converter", "os_print", "unknown"}, {"editor", "image_editor", "office_suite"}),
}


def assess_for_doc_type(prov: Dict[str, Any], doc_type: str, learned: Optional[LearnedFingerprints] = None
                        ) -> List[Finding]:
    """Advisory findings once the document type is known."""
    fs: List[Finding] = []
    if not prov:
        return fs
    for s in prov.get("tamper_signals", []):
        sev = "high" if "AFTER signing" in s else "medium" if ("editing tool" in s or "future" in s or "re-saved" in s) else "low"
        fs.append(Finding("prov.tamper_signal", sev, "Possible tampering: " + s, "", "provenance", advisory=True))
    exp = _EXPECT.get(doc_type)
    cat = prov.get("generator_category", "unknown")
    if exp and cat in exp[1]:
        fs.append(Finding("prov.unexpected_generator", "medium",
                          f"A {doc_type.replace('_', ' ')} is not normally produced by {prov.get('generator_family') or cat}",
                          f"Generator category '{cat}' (producer: {prov.get('producer') or prov.get('software') or 'n/a'}).",
                          "provenance", advisory=True))
    if learned is not None and doc_type:
        m = learned.match(prov, doc_type)
        prov["issuer_match"] = m
        if m["matched"]:
            fs.append(Finding("prov.issuer_match", "info", f"Generator matches learned genuine issuer: {m['issuer']}",
                              f"similarity {m['score']}", "provenance", advisory=True))
        elif m["candidates_for_type"]:
            fs.append(Finding("prov.issuer_mismatch", "medium", "Generator does not match any learned genuine issuer",
                              f"{m['candidates_for_type']} learned fingerprint(s) exist for this type; best similarity {m['score']}.",
                              "provenance", advisory=True))
    if prov.get("gps_present"):
        fs.append(Finding("privacy.gps", "info", "Image carries GPS location metadata", "", "privacy", advisory=True))
    if prov.get("signed") and prov.get("signature_intact"):
        fs.append(Finding("prov.signature_intact", "info", "Digital signature present and covers the whole file",
                          "Coverage only: the certificate chain is not validated here.", "provenance", advisory=True))
    return fs
