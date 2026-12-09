"""SecureIntake: the single entry point of the security gate.

    admit(path) -> ScanReport     (decision: allow | block | needs_password)

Flow: copy to quarantine (size-capped, hashed) -> deny-list / known-good lookup -> type & name checks ->
bytes-only scan -> optional ClamAV -> sandboxed inspection (-> decrypt -> re-scan) -> rules -> provenance ->
verdict + policy -> promote (allow) or discard (block) -> audit log. Every outcome is audited.
"""
from __future__ import annotations

import hashlib
import shutil
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional

from docparser.config import PipelineConfig
from docparser.security import rules
from docparser.security.antivirus import add_to_denylist, clamav_scan, load_denylist
from docparser.security.audit import AuditLog
from docparser.security.filetypes import IMAGE_TYPES, check_type, detect_type, read_head, sanitize_filename
from docparser.security.fingerprints import LearnedFingerprints
from docparser.security.models import Finding, ScanReport
from docparser.security.provenance import build_provenance
from docparser.security.sandbox import Sandbox, isolation_level
from docparser.security.static import static_scan

GATE_VERSION = "1"


class TooLarge(Exception):
    pass


def _copy_capped(src: Path, dst: Path, cap: int) -> tuple[str, int]:
    """Stream src -> dst, hashing while copying; the hash is of exactly the bytes that will be scanned and parsed."""
    h, n = hashlib.sha256(), 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while chunk := fi.read(1 << 20):
            n += len(chunk)
            if n > cap:
                raise TooLarge(n)
            h.update(chunk)
            fo.write(chunk)
    return h.hexdigest(), n


def _dedupe(fs: List[Finding]) -> List[Finding]:
    seen, out = set(), []
    for f in fs:
        k = f.code if f.category == "payload" else (f.code, f.detail)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


class SecureIntake:
    def __init__(self, cfg: PipelineConfig, emit: Optional[Callable[[str], None]] = None):
        self.cfg, self.sec = cfg, cfg.security
        self.root = Path(cfg.output_root).resolve()
        self.dir = self.root / "_security"
        self.emit = emit or (lambda m: None)
        self.audit: Optional[AuditLog] = AuditLog(self.dir / "audit.sqlite3") if self.sec.audit else None
        self.learned = LearnedFingerprints(self.dir / "fingerprints.json")
        self.sandbox = Sandbox(self.sec, self.dir / "work")
        self.denylist = Path(self.sec.blocklist_file) if self.sec.blocklist_file else self.dir / "blocklist.txt"

    # ------------------------------------------------------------------------------------------------ public
    def admit(self, src: str | Path, *, original_name: Optional[str] = None, passwords: Optional[List[str]] = None,
              source: str = "api", user: Optional[str] = None, record: bool = True, promote: bool = True) -> ScanReport:
        t0 = time.perf_counter()
        src = Path(src).resolve()
        name, name_findings = sanitize_filename(original_name or src.name)
        rep = ScanReport(attempt_id=uuid.uuid4().hex[:12], filename=name, extension=Path(name).suffix.lower(),
                         isolation=isolation_level() if self.sec.sandbox else "none")
        rep.add(*name_findings)
        qdir = self.root / "_quarantine"
        qpath = qdir / f"{rep.attempt_id}.upload"
        temps: List[Path] = [qpath]
        try:
            try:
                rep.sha256, rep.size = _copy_capped(src, qpath, self.sec.max_file_mb << 20)
            except TooLarge as e:
                rep.add(Finding("file.too_large", "high", "File is too large",
                                f"Limit is {self.sec.max_file_mb} MB.", "filetype", blocking=True))
                rep.size = int(str(e))
            if not rep.findings or not any(f.code == "file.too_large" for f in rep.findings):
                self._inspect(qpath, rep, passwords, temps)
            rules.decide(rep, self.sec)
            if rep.needs_password and rep.decision == "allow":
                rep.decision = "needs_password"
            self._finish(rep, qpath, temps, promote)
        finally:
            for t in temps:
                t.unlink(missing_ok=True)
        rep.seconds = time.perf_counter() - t0
        if record and self.audit:
            self.audit.append(rep.attempt_id, "admission", {
                "score": rep.score, "size": rep.size, "detected_type": rep.detected_type, "reasons": rep.reasons,
                "findings": [f.to_dict() for f in rep.findings], "policy": self.sec.policy, "gate_version": GATE_VERSION,
                "encrypted": rep.encrypted, "decrypted": rep.decrypted, "isolation": rep.isolation,
                "metadata": rep.metadata, "provenance": rep.provenance, "known_good_cached": rep.known_good_cached,
                "seconds": round(rep.seconds, 2)},
                sha256=rep.sha256, filename=rep.filename, source=source, user=user, verdict=rep.verdict,
                decision=rep.decision)
        return rep

    # ----------------------------------------------------------------------------------------------- stages
    def _inspect(self, qpath: Path, rep: ScanReport, passwords: Optional[List[str]], temps: List[Path]) -> None:
        sec = self.sec
        if rep.sha256 in load_denylist(self.denylist):
            rep.add(Finding("reputation.denylisted", "critical", "File hash is on the local deny list",
                            "Previously blocked or manually denied.", "reputation"))
            return
        if self._try_known_good(qpath, rep):
            return
        self.emit("Security: checking file type and signatures...")
        head = read_head(qpath)
        detected = detect_type(head)
        rep.detected_type = detected
        rep.add(*check_type(rep.filename, detected, sec.allowed_extensions))
        if self._blocking(rep):
            return
        static_f, static = static_scan(qpath, detected, rep.size, sec)
        rep.add(*static_f)
        if sec.clamav:
            rep.add(*clamav_scan(qpath))
        if self._blocking(rep):                                   # fail fast: never hand a known-bad file to a parser
            return
        if not sec.sandbox:
            rep.add(Finding("sandbox.disabled", "info", "Sandbox disabled - structural inspection skipped", "",
                            "sandbox", advisory=True))
            return

        self.emit("Security: inspecting structure in isolated sandbox...")
        cands = ([""] if sec.try_empty_password else []) + [p for p in (passwords or []) if p != ""]
        dec = qpath.with_suffix(".dec")
        temps.append(dec)
        res = self.sandbox.inspect(qpath, passwords=cands, decrypt_to=dec)
        rep.isolation = res.isolation
        rep.add(*rules.sandbox_findings(res))
        facts = res.facts or {}
        if not facts:
            return
        rep.metadata = facts.get("metadata", {})
        pdf, ole = facts.get("pdf") or {}, facts.get("ole") or {}
        enc_pkg = bool((static.get("ole") or {}).get("encrypted_package"))
        if pdf.get("encrypted") or enc_pkg or ole.get("encrypted"):
            rep.encrypted = True
            self.emit("Security: file is password-protected")
        if pdf.get("needs_password") or ole.get("needs_password") or (enc_pkg and not ole.get("decrypted")):
            rep.needs_password = True
            if ole.get("decrypt_unavailable"):
                rep.add(Finding("encryption.tool_missing", "low", "Password-protected Office file: decryption tool missing",
                                ole["decrypt_unavailable"] + " (pip install msoffcrypto-tool)", "encryption", advisory=True))
            return
        rep.add(*rules.evaluate_facts(facts, static, sec))
        if sec.provenance:
            kind = "pdf" if detected == "pdf" else "image" if detected in IMAGE_TYPES else "office" if detected == "zip" else ""
            if kind:
                rep.provenance = build_provenance(kind, rep.metadata, static, pdf, self.learned)
        if rep.encrypted and dec.exists():
            rep.decrypted = True
            self.emit("Security: password accepted - re-scanning the decrypted copy...")
            d_head = read_head(dec)
            d_type = detect_type(d_head)
            sf, st2 = static_scan(dec, d_type, dec.stat().st_size, sec)
            rep.add(*sf)
            if not self._blocking(rep):
                res2 = self.sandbox.inspect(dec)
                rep.add(*rules.sandbox_findings(res2))
                if res2.facts:
                    rep.add(*rules.evaluate_facts(res2.facts, st2, sec))
            rep.admitted_path = str(dec)

    @staticmethod
    def _blocking(rep: ScanReport) -> bool:
        return any(f.blocking and not f.advisory for f in rep.findings)

    def _try_known_good(self, qpath: Path, rep: ScanReport) -> bool:
        if not (self.sec.skip_known_good and self.audit):
            return False
        prior = self.audit.last_admission(rep.sha256)
        d = (prior or {}).get("data", {})
        if not (prior and prior["decision"] == "allow" and d.get("gate_version") == GATE_VERSION
                and d.get("policy") == self.sec.policy and not d.get("encrypted")):
            return False
        # type/extension checks depend on the *current* name, so always redo those; reuse the heavy results
        rep.detected_type = d.get("detected_type", "")
        rep.add(*check_type(rep.filename, rep.detected_type, self.sec.allowed_extensions))
        for fd in d.get("findings", []):
            if fd.get("category") not in ("filetype",) and not fd["code"].startswith("name."):
                rep.add(Finding(**fd))
        rep.metadata, rep.provenance = d.get("metadata", {}), d.get("provenance", {})
        rep.known_good_cached = True
        self.emit("Security: previously verified file - heavy checks skipped")
        return True

    def _finish(self, rep: ScanReport, qpath: Path, temps: List[Path], promote: bool) -> None:
        rep.findings = _dedupe(rep.findings)
        if rep.decision == "allow" and promote:
            src = Path(rep.admitted_path) if rep.admitted_path else qpath
            dest = self.root / "_uploads" / rep.sha256[:16] / rep.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            rep.admitted_path = str(dest)
        elif rep.decision == "block":
            if rep.verdict == "malicious" and self.sec.auto_blocklist and any(
                    f.blocking and f.category != "sandbox" for f in rep.findings):
                add_to_denylist(self.denylist, rep.sha256, f"{rep.filename}: {rep.reasons[0] if rep.reasons else ''}")
            if self.sec.retain_blocked and qpath.exists():
                dst = self.root / "_quarantine" / "blocked" / f"{rep.sha256}.quarantined"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(qpath), str(dst))
