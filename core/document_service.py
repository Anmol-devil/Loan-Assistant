from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.docparser_adapter import get_stage0_adapter
from module_aggregator import build_module1_output
from multiformated_reconciliation import analyze_document
from extractor.universal_doc_extractor import extract_universal_document

CACHE_SCHEMA_VERSION = "4.3.1"
CACHE_DIR = Path(os.getenv("DOCPARSER_OUTPUT", "parsed_output")) / "_loan_cache"


def _make_cache_key(sha256: str, tenant_id: str, use_llm: bool, mode: str = "module1") -> str:
    raw = f"{CACHE_SCHEMA_VERSION}|{mode}|{sha256}|{tenant_id}|{int(bool(use_llm))}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _load_cached(cache_key: str) -> Optional[Dict[str, Any]]:
    path = CACHE_DIR / f"{cache_key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_cached(cache_key: str, payload: Dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = CACHE_DIR / f"{cache_key}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def process_loan_document(
    file_path: str,
    original_filename: Optional[str] = None,
    *,
    password: Optional[str] = None,
    tenant_id: str = "default_lender",
    use_llm: bool = True,
    use_cache: bool = True,
    source: str = "streamlit",
    user: Optional[str] = None,
    family_d_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Unified Stage 0 -> Module 1 pipeline returning either a Stage 0 halt payload or Section 4.3 JSON."""
    eff_name = original_filename or os.path.basename(file_path)
    adapter = get_stage0_adapter()

    # 1. Stage 0A: Security Gate + In-Memory Password Unlock
    stage0 = adapter.inspect_and_unlock(
        file_path,
        original_filename=eff_name,
        password=password,
        source=source,
        user=user,
    )

    if stage0["is_blocked"]:
        return {
            "status": "BLOCKED_SECURITY",
            "is_blocked": True,
            "is_password_protected": False,
            "filename": eff_name,
            "message": "; ".join(stage0["reasons"]) or "File blocked by Stage 0 security policy.",
            "stage0_security": stage0,
        }

    if stage0["is_password_protected"]:
        msg = (
            "Incorrect password provided. Please try again."
            if password
            else "This file is password-protected. Enter the password to unlock and verify it."
        )
        return {
            "status": "PASSWORD_PROTECTED",
            "is_blocked": False,
            "is_password_protected": True,
            "error_code": "PASSWORD_PROTECTED_FILE",
            "filename": eff_name,
            "message": msg,
            "stage0_security": stage0,
        }

    clean_path = stage0["working_path"]
    cleanup_path = stage0["cleanup_path"]

    try:
        gate = adapter.check_content_gate(clean_path)
        if gate["is_blocked"]:
            adapter.log_outcome(
                stage0["attempt_id"],
                "content_gate_blocked",
                {"content_gate": gate},
                sha256=stage0["sha256"],
                filename=eff_name,
                source=source,
                user=user,
                verdict="rejected_prose",
                decision="block",
            )
            return {
                "status": "REJECTED_NON_DOCUMENT",
                "is_blocked": True,
                "is_password_protected": False,
                "filename": eff_name,
                "message": "; ".join(gate["reasons"]) or "Uploaded file appears to be an article or general prose, not a financial/KYC document.",
                "stage0_security": stage0,
                "stage0_content_gate": gate,
            }

        # 3. Stage 0C: SHA-256 Result Cache (skipped if family_d_report is supplied)
        cache_key = _make_cache_key(stage0["sha256"], tenant_id, use_llm, mode="module1") if stage0["sha256"] else ""
        if use_cache:
            cached = _load_cached(cache_key)
            if cached is not None:
                live_stage0 = {
                    k: v for k, v in stage0.items() if k not in ("working_path", "cleanup_path")
                }
                prev_stage0 = cached.get("stage0_security") or {}
                if not live_stage0.get("provenance_warnings") and prev_stage0.get("provenance_warnings"):
                    live_stage0["provenance_warnings"] = prev_stage0["provenance_warnings"]
                if not live_stage0.get("provenance") and prev_stage0.get("provenance"):
                    live_stage0["provenance"] = prev_stage0["provenance"]

                cached["stage0_security"] = live_stage0
                cached["cache_hit"] = True
                cached["filename"] = eff_name
                adapter.log_outcome(
                    stage0["attempt_id"],
                    "module1_cache_hit",
                    {"cache_key": cache_key, "triage_band": cached.get("triage_band")},
                    sha256=stage0["sha256"],
                    filename=eff_name,
                    source=source,
                    user=user,
                    verdict=str(cached.get("triage_band") or "clean").lower(),
                    decision="allow",
                )
                return cached

        # 4. Stages 1-4: Core Module 1 Engine (receives raw decrypted PDF/image with intact bboxes & pixels)
        raw_report = analyze_document(clean_path, original_filename=eff_name, use_llm=use_llm)
        if raw_report.get("is_password_protected"):
            return {
                "status": "PASSWORD_PROTECTED",
                "is_blocked": False,
                "is_password_protected": True,
                "error_code": "PASSWORD_PROTECTED_FILE",
                "filename": eff_name,
                "message": raw_report.get("message", "Password required to unlock document."),
                "stage0_security": stage0,
            }

        module1_payload = build_module1_output(
            clean_path,
            raw_report,
            tenant_id=tenant_id,
            family_d_report=family_d_report,
        )
        id_card = module1_payload.get("identity_card") or {}
        fin_rec = module1_payload.get("extracted_financials") or {}
        doc_code = fin_rec.get("document_type") or id_card.get("doc_code", "")

        if doc_code == "BANK_STATEMENT":
            unknown_bank = str(id_card.get("issuing_bank") or "UNKNOWN").strip().upper() in ("", "UNKNOWN", "N/A", "NONE")
            unknown_holder = str(id_card.get("holder_name") or "Unknown Holder").strip().lower() in ("", "unknown", "unknown holder", "n/a")
            no_identifiers = not id_card.get("account_number") and not id_card.get("ifsc_code")
            tx_count = len(fin_rec.get("transactions") or [])
            missing_headers = any("transaction table headers" in str(i).lower() for i in (fin_rec.get("issues") or []))

            if unknown_bank and unknown_holder and no_identifiers and (missing_headers or tx_count <= 3):
                adapter.log_outcome(
                    stage0["attempt_id"],
                    "module1_rejected_non_bank",
                    {"tx_count": tx_count, "missing_headers": missing_headers},
                    sha256=stage0["sha256"],
                    filename=eff_name,
                    source=source,
                    user=user,
                    verdict="rejected_prose",
                    decision="block",
                )
                return {
                    "status": "REJECTED_NON_DOCUMENT",
                    "is_blocked": True,
                    "is_password_protected": False,
                    "filename": eff_name,
                    "message": (
                        "Document could not be verified as a valid Bank Statement "
                        "(no issuing bank, account number, IFSC, or transaction ledger headers found)."
                    ),
                    "stage0_security": {k: v for k, v in stage0.items() if k not in ("working_path", "cleanup_path")},
                    "stage0_content_gate": {
                        **gate,
                        "decision": "block",
                        "method": "bank_statement_sanity_guard",
                    },
                }

        # Attach advisory doc-type provenance notes WITHOUT mutating Family B risk scores on clean files
        doc_code = (module1_payload.get("identity_card") or {}).get("doc_code", "")
        extra_prov = adapter.assess_doc_type_provenance(stage0.get("provenance") or {}, doc_code)
        all_prov_warnings = list(dict.fromkeys((stage0.get("provenance_warnings") or []) + extra_prov))

        public_stage0 = {k: v for k, v in stage0.items() if k not in ("working_path", "cleanup_path")}
        public_stage0["provenance_warnings"] = all_prov_warnings

        module1_payload["status"] = "PROCESSED"
        module1_payload["cache_hit"] = False
        module1_payload["stage0_security"] = public_stage0
        module1_payload["stage0_content_gate"] = gate

        if use_cache and cache_key and family_d_report is None:
            _save_cached(cache_key, module1_payload)

        adapter.log_outcome(
            stage0["attempt_id"],
            "module1_completed",
            {
                "doc_code": doc_code,
                "triage_band": module1_payload.get("triage_band"),
                "overall_document_risk_score": module1_payload.get("overall_document_risk_score"),
                "findings_count": len(module1_payload.get("structured_findings") or []),
                "decrypted": stage0.get("decrypted", False),
            },
            sha256=stage0["sha256"],
            filename=eff_name,
            source=source,
            user=user,
            verdict=module1_payload.get("triage_band", ""),
            decision="allow",
        )
        return module1_payload
    finally:
        # Never leave decrypted PDFs or promoted PII copies sitting on disk
        adapter.cleanup_working_file(cleanup_path)


def extract_document_secure(
    file_path: str,
    original_filename: Optional[str] = None,
    *,
    password: Optional[str] = None,
    ocr_mode: str = "fast",
    include_spans: bool = False,
    source: str = "streamlit_extractor",
) -> Dict[str, Any]:
    """Unified Stage 0 -> Module 2 Local Extractor pipeline."""
    eff_name = original_filename or os.path.basename(file_path)
    adapter = get_stage0_adapter()
    stage0 = adapter.inspect_and_unlock(
        file_path,
        original_filename=eff_name,
        password=password,
        source=source,
    )

    if stage0["is_blocked"]:
        return {
            "status": "BLOCKED_SECURITY",
            "is_blocked": True,
            "message": "; ".join(stage0["reasons"]) or "File blocked by security gate.",
            "stage0_security": stage0,
        }
    if stage0["is_password_protected"]:
        return {
            "status": "PASSWORD_PROTECTED",
            "is_password_protected": True,
            "message": "Enter the document password to unlock and extract it.",
            "stage0_security": stage0,
        }

    clean_path = stage0["working_path"]
    try:
        result = extract_universal_document(clean_path, ocr_mode=ocr_mode, include_spans=include_spans)
        result["stage0_security"] = {k: v for k, v in stage0.items() if k not in ("working_path", "cleanup_path")}
        return result
    finally:
        adapter.cleanup_working_file(stage0["cleanup_path"])


def get_audit_attempts(limit: int = 200, decision: str = "", verdict: str = "", text: str = "") -> List[Dict[str, Any]]:
    return get_stage0_adapter().list_audit_attempts(limit=limit, decision=decision, verdict=verdict, text=text)


def verify_audit_integrity() -> Dict[str, Any]:
    return get_stage0_adapter().verify_audit_chain()