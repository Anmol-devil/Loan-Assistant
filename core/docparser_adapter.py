from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import docx
import pymupdf

from docparser.config import ContentGateConfig, PipelineConfig, SecurityConfig
from docparser.gating import ContentGate
from docparser.security.audit import AuditLog
from docparser.security.intake import SecureIntake, TooLarge
from docparser.security.provenance import assess_for_doc_type

_DOC_CODE_TO_DOCPARSER_TYPE = {
    "BANK_STATEMENT": "bank_statement",
    "SALARY_SLIP": "salary_slip",
    "PAN_CARD": "pan",
    "AADHAAR_CARD": "aadhaar",
    "VOTER_ID": "voter_id",
}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class DocparserStage0Adapter:
    """Thin adapter exposing ONLY Stage 0 (Security Gate, Password Unlock, Content Gate, Audit Log)."""

    def __init__(self, output_root: Optional[str] = None) -> None:
        out_dir = output_root or os.getenv("DOCPARSER_OUTPUT", "parsed_output")
        self.output_root = Path(out_dir)

        sec_cfg = SecurityConfig(
            enabled=True,
            policy=os.getenv("DOCPARSER_SECURITY_POLICY", "balanced"),
            try_empty_password=True,
            clamav=_env_bool("DOCPARSER_CLAMAV", default=False),
            skip_known_good=True,
            retain_blocked=False,
            provenance=True,
            audit=True,
        )

        # Keep local LLM judge opt-in so Windows CPU / Streamlit Cloud never stalls waiting on Ollama
        gate_cfg = ContentGateConfig(
            enabled=True,
            mode="balanced",
            uncertain_action="allow",
            use_llm=_env_bool("DOCPARSER_USE_LLM_JUDGE", default=False),
            llm_model=os.getenv("DOCPARSER_JUDGE_MODEL", "qwen2.5:3b"),
            llm_host=os.getenv("DOCPARSER_OLLAMA_HOST", os.getenv("OLLAMA_HOST", "")),
            llm_timeout=20,
            llm_auto_pull=False,
        )

        self.cfg = PipelineConfig(
            output_root=str(self.output_root),
            use_cache=False,
            security=sec_cfg,
            content_gate=gate_cfg,
        )
        self._intake = SecureIntake(self.cfg)
        self._content_gate = ContentGate(
            self.cfg.content_gate,
            ollama_host=gate_cfg.llm_host or "http://localhost:11434",
        )
        self._audit = self._resolve_audit_log()

    def _resolve_audit_log(self) -> Optional[AuditLog]:
        for attr in ("audit", "_audit", "audit_log", "_audit_log"):
            inst = getattr(self._intake, attr, None)
            if isinstance(inst, AuditLog):
                return inst

        sec_dir = self.output_root / "_security"
        if sec_dir.exists():
            for cand in sorted(sec_dir.glob("*.db")) + sorted(sec_dir.glob("*.sqlite*")):
                return AuditLog(cand)
        sec_dir.mkdir(parents=True, exist_ok=True)
        return AuditLog(sec_dir / "audit.db")

    def inspect_and_unlock(
        self,
        file_path: str,
        original_filename: Optional[str] = None,
        password: Optional[str] = None,
        source: str = "streamlit",
        user: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Runs Stage 0 security inspection and optional in-memory password decryption."""
        eff_name = original_filename or os.path.basename(file_path)
        pw_list = [password] if password else None

        try:
            report = self._intake.admit(
                file_path,
                original_name=eff_name,
                passwords=pw_list,
                source=source,
                user=user,
                record=True,
                promote=True,
            )
        except TooLarge as exc:
            return {
                "status": "BLOCKED_SECURITY",
                "is_blocked": True,
                "is_password_protected": False,
                "filename": eff_name,
                "attempt_id": "",
                "sha256": "",
                "decision": "block",
                "verdict": "blocked",
                "score": 100,
                "reasons": [str(exc) or "Uploaded file exceeds maximum allowed size."],
                "findings": [],
                "provenance": {},
                "provenance_warnings": [],
                "working_path": None,
                "cleanup_path": None,
                "isolation": "none",
                "known_good_cached": False,
                "seconds": 0.0,
            }

        decision_low = (report.decision or "").lower()
        needs_pw = bool(report.needs_password or decision_low == "needs_password")
        is_blocked = decision_low == "block"

        if is_blocked:
            status = "BLOCKED_SECURITY"
        elif needs_pw:
            status = "PASSWORD_PROTECTED"
        else:
            status = "ALLOWED"

        admitted = report.admitted_path or ""
        working_path = admitted if (admitted and os.path.exists(admitted)) else file_path

        # Mark promoted/decrypted copies inside output_root for immediate post-run deletion
        cleanup_path = None
        if admitted and os.path.exists(admitted):
            try:
                if Path(admitted).resolve() != Path(file_path).resolve():
                    cleanup_path = admitted
            except Exception:
                cleanup_path = admitted

        findings_dicts = [f.to_dict() for f in (report.findings or [])]
        advisory_warnings = [
            f"{f.title}: {f.detail}".strip(": ")
            for f in (report.findings or [])
            if getattr(f, "advisory", False) or getattr(f, "category", "") == "provenance"
        ]

        return {
            "status": status,
            "is_blocked": is_blocked,
            "is_password_protected": needs_pw,
            "filename": report.filename or eff_name,
            "attempt_id": report.attempt_id,
            "sha256": report.sha256,
            "decision": report.decision,
            "verdict": report.verdict,
            "score": report.score,
            "reasons": list(report.reasons or []),
            "findings": findings_dicts,
            "encrypted": bool(report.encrypted),
            "decrypted": bool(report.decrypted),
            "isolation": report.isolation,
            "metadata": dict(report.metadata or {}),
            "provenance": dict(report.provenance or {}),
            "provenance_warnings": advisory_warnings,
            "working_path": working_path if status == "ALLOWED" else None,
            "cleanup_path": cleanup_path,
            "known_good_cached": bool(report.known_good_cached),
            "seconds": round(float(report.seconds or 0.0), 3),
        }

    @staticmethod
    def _extract_quick_native_text(file_path: str, max_pages: int = 2) -> str:
        ext = Path(file_path).suffix.lower()
        try:
            if ext == ".pdf":
                parts: List[str] = []
                with pymupdf.open(file_path) as doc:
                    for i in range(min(len(doc), max_pages)):
                        txt = (doc[i].get_text("text") or "").strip()
                        if txt:
                            parts.append(txt)
                return "\n".join(parts)
            if ext == ".docx":
                d = docx.Document(file_path)
                parts = [p.text.strip() for p in d.paragraphs if p.text.strip()]
                for tbl in d.tables[:2]:
                    for row in tbl.rows[:15]:
                        parts.append(" | ".join(c.text.strip() for c in row.cells if c.text.strip()))
                return "\n".join(parts)
        except Exception:
            return ""
        return ""

    def check_content_gate(
        self,
        file_path: str,
        sample_text: Optional[str] = None,
        known_type_conf: float = 0.0,
    ) -> Dict[str, Any]:
        """Rejects essays/articles before heavy parsing while leaving scanned images untouched."""
        ext = Path(file_path).suffix.lower()
        if ext in {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"} and not sample_text:
            return {
                "is_blocked": False,
                "decision": "allow",
                "method": "skipped_raster_image",
                "category": "image",
                "document_score": 0.0,
                "prose_score": 0.0,
                "reasons": [],
                "warning": "",
            }

        text = sample_text if sample_text is not None else self._extract_quick_native_text(file_path)
        word_count = len(text.split())
        if word_count < 25:
            return {
                "is_blocked": False,
                "decision": "allow",
                "method": "skipped_low_native_text",
                "category": "scanned_or_short",
                "document_score": 0.0,
                "prose_score": 0.0,
                "reasons": [],
                "warning": "",
            }

        verdict = self._content_gate.check(text, known_type_conf=known_type_conf)
        dec_low = (verdict.decision or "").lower()
        is_blocked = dec_low in {"block", "blocked", "reject", "rejected"}
        return {
            "is_blocked": is_blocked,
            "decision": verdict.decision,
            "method": verdict.method,
            "category": verdict.category,
            "document_score": round(float(verdict.document_score), 3),
            "prose_score": round(float(verdict.prose_score), 3),
            "reasons": list(verdict.reasons or []),
            "warning": verdict.warning or "",
        }

    def assess_doc_type_provenance(self, provenance: Dict[str, Any], doc_code: str) -> List[str]:
        """Returns advisory provenance notes tuned for the classified document type."""
        dp_type = _DOC_CODE_TO_DOCPARSER_TYPE.get((doc_code or "").upper())
        if not provenance or not dp_type:
            return []
        try:
            findings = assess_for_doc_type(provenance, dp_type)
            return [f"{f.title}: {f.detail}".strip(": ") for f in (findings or [])]
        except Exception:
            return []

    def log_outcome(
        self,
        attempt_id: str,
        event: str,
        data: Optional[Dict[str, Any]] = None,
        *,
        sha256: str = "",
        filename: str = "",
        source: str = "streamlit",
        user: Optional[str] = None,
        verdict: str = "",
        decision: str = "",
    ) -> None:
        if not self._audit or not attempt_id:
            return
        try:
            self._audit.append(
                attempt_id,
                event,
                data or {},
                sha256=sha256,
                filename=filename,
                source=source,
                user=user,
                verdict=verdict,
                decision=decision,
            )
        except Exception:
            pass

    def list_audit_attempts(
        self,
        limit: int = 200,
        decision: str = "",
        verdict: str = "",
        text: str = "",
    ) -> List[Dict[str, Any]]:
        if not self._audit:
            return []
        return self._audit.attempts(limit=limit, decision=decision, verdict=verdict, text=text)

    def verify_audit_chain(self) -> Dict[str, Any]:
        if not self._audit:
            return {"ok": False, "error": "Audit log unavailable"}
        return self._audit.verify()

    def export_audit_csv(self, dest: str | Path) -> int:
        if not self._audit:
            return 0
        return self._audit.export_csv(Path(dest))

    @staticmethod
    def cleanup_working_file(cleanup_path: Optional[str]) -> None:
        if cleanup_path and os.path.exists(cleanup_path):
            try:
                os.remove(cleanup_path)
            except Exception:
                pass


_ADAPTER_SINGLETON: Optional[DocparserStage0Adapter] = None


def get_stage0_adapter() -> DocparserStage0Adapter:
    global _ADAPTER_SINGLETON
    if _ADAPTER_SINGLETON is None:
        _ADAPTER_SINGLETON = DocparserStage0Adapter()
    return _ADAPTER_SINGLETON