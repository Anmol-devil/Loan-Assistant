"""Command line interface:  docparse {parse,classify,scan,audit,fingerprint,doctor,pull-model,ui}"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from docparser.config import PipelineConfig
from docparser.extraction.masking import mask_value


def _config_from_args(a: argparse.Namespace) -> PipelineConfig:
    cfg = PipelineConfig.from_env()
    if getattr(a, "output", None):
        cfg.output_root = a.output
    if getattr(a, "route", None):
        cfg.routing.force_route = a.route
    if getattr(a, "model", None):
        cfg.glm.model = a.model
    if getattr(a, "host", None):
        cfg.glm.host = a.host
    if getattr(a, "workers", None):
        cfg.glm.workers = a.workers
    if getattr(a, "no_verify", False):
        cfg.verify = False
    if getattr(a, "no_classify", False):
        cfg.classifier.enabled = False
    if getattr(a, "no_escalate", False):
        cfg.classifier.escalate_to_glm = False
    if getattr(a, "policy", None):
        cfg.security.policy = a.policy
    if getattr(a, "no_security", False):
        cfg.security.enabled = False
    if getattr(a, "no_content_gate", False):
        cfg.content_gate.enabled = False
    if getattr(a, "no_llm_judge", False):
        cfg.content_gate.use_llm = False
    return cfg


def _passwords(a: argparse.Namespace) -> List[str]:
    pw: List[str] = list(getattr(a, "password", None) or [])
    pf = getattr(a, "password_file", None)
    if pf:
        pw += [ln.rstrip("\r\n") for ln in Path(pf).read_text(encoding="utf-8").splitlines() if ln.strip()]
    return pw


def _cmd_parse(a: argparse.Namespace) -> int:
    from docparser.pipeline import DocumentPipeline
    pipe = DocumentPipeline(_config_from_args(a), on_event=lambda m: print(f"  .. {m}", file=sys.stderr))
    pw = _passwords(a)
    results = [pipe.process(f, force=a.force, passwords=pw or None, source="cli") for f in a.files]
    for r in results:
        print(r)
        if r.ok and r.id_fields:
            for name, f in r.id_fields["fields"].items():
                val = f["value"] if a.show_sensitive else mask_value(name, f["value"])
                print(f"        {name:<22} {val}   ({f['confidence']:.0%})")
            if r.summary.get("needs_review"):
                print("        ! needs review: missing", r.id_fields["missing_required"] + r.id_fields["missing_expected"])
        if not r.ok and r.status == "blocked":
            for f in r.security.get("findings", []):
                if not f.get("advisory"):
                    print(f"        - [{f['severity']}] {f['title']}")
        if not r.ok and r.status == "not_document":
            for why in r.content_gate.get("reasons", [])[:6]:
                print(f"        - {why}")
        if not r.ok and r.status == "needs_password":
            print("        use --password / --password-file")
    return 0 if all(r.ok for r in results) else 1


def _cmd_scan(a: argparse.Namespace) -> int:
    """Security check only: nothing is parsed, nothing is kept (the attempt is still audited)."""
    from docparser.security import SecureIntake
    cfg = _config_from_args(a)
    intake = SecureIntake(cfg)
    pw, code = _passwords(a), 0
    for f in a.files:
        rep = intake.admit(f, passwords=pw or None, source="cli", promote=False)
        print(f"{rep.filename}: {rep.verdict.upper()} -> {rep.decision.upper()}  score={rep.score}  "
              f"type={rep.detected_type}  isolation={rep.isolation}  sha256={rep.sha256[:16]}")
        for fd in rep.findings:
            if a.verbose or fd.severity != "info":
                print(f"    [{fd.severity:<8}]{' (advisory)' if fd.advisory else ''} {fd.title}")
        if rep.provenance:
            print(f"    generator: {rep.provenance.get('generator', '?')} ({rep.provenance.get('generator_category', '?')})")
        code |= rep.decision != "allow"
    return int(code)


def _audit_log(a: argparse.Namespace):
    from docparser.security import AuditLog
    cfg = _config_from_args(a)
    return AuditLog(Path(cfg.output_root) / "_security" / "audit.sqlite3")


def _cmd_audit(a: argparse.Namespace) -> int:
    log = _audit_log(a)
    if a.action == "list":
        for r in log.attempts(limit=a.limit, decision=a.decision or "", verdict=a.verdict or "", text=a.text or ""):
            print(f"{r['ts'][:19]}  {r['attempt_id']}  {r['decision']:<14} {r['verdict']:<10} "
                  f"{r.get('content_decision') or '-':<6} {r['filename']}")
    elif a.action == "show":
        evs = log.events(a.target)
        if not evs:
            print("no such attempt")
            return 1
        print(json.dumps(evs, indent=2, default=str))
    elif a.action == "verify":
        v = log.verify()
        print(f"audit chain OK ({v['count']} events)" if v["ok"] else f"AUDIT CHAIN BROKEN at seq {v['bad_seq']}: {v['reason']}")
        return 0 if v["ok"] else 2
    elif a.action == "export":
        n = log.export_csv(Path(a.target))
        print(f"wrote {n} attempts to {a.target}")
    elif a.action == "head":
        seq, h = log.head()
        print(f"{seq} {h}")
    return 0


def _cmd_fingerprint(a: argparse.Namespace) -> int:
    from docparser.security import LearnedFingerprints, SecureIntake
    cfg = _config_from_args(a)
    intake = SecureIntake(cfg)
    if a.action == "list":
        for fp in intake.learned.all():
            print(json.dumps(fp))
        return 0
    rep = intake.admit(a.file, passwords=_passwords(a) or None, source="cli", record=False, promote=False)
    if rep.decision != "allow" or not rep.provenance:
        print(f"Cannot learn from this file (decision={rep.decision}, provenance={'yes' if rep.provenance else 'none'}).")
        return 1
    fp = intake.learned.add(rep.provenance, a.issuer, a.doc_type or "")
    print("Learned:", json.dumps(fp))
    return 0


def _cmd_classify(a: argparse.Namespace) -> int:
    from docparser.pipeline import DocumentPipeline
    pipe = DocumentPipeline(_config_from_args(a))
    code = 0
    for f in a.files:
        try:
            prof, cls = pipe.classify(f)
        except Exception as e:
            print(f"{f}: FAILED {type(e).__name__}: {e}")
            code = 1
            continue
        if cls is None:
            print(f"{prof.filename}: not classified (kind={prof.kind}); route would be {prof.route}")
        else:
            print(f"{prof.filename}: {cls.label} [{cls.tier}] confidence={cls.confidence:.0%} via {cls.method}")
            if a.verbose:
                print("   scores:", json.dumps(cls.scores))
                print("   evidence:", ", ".join(cls.evidence))
    return code


def _cmd_doctor(a: argparse.Namespace) -> int:
    from docparser.health import run_checks
    bad = False
    for c in run_checks(_config_from_args(a), deep=a.deep):
        mark = "OK  " if c.ok else ("FAIL" if c.required else "WARN")
        print(f"[{mark}] {c.name}: {c.detail}")
        bad |= (not c.ok) and c.required
    return 1 if bad else 0


def _cmd_pull_model(a: argparse.Namespace) -> int:
    from docparser.engines.ollama_client import OllamaClient
    from docparser.errors import OcrUnavailable
    import dataclasses
    cfg = _config_from_args(a)
    wanted = {"ocr": [cfg.glm.model], "judge": [cfg.content_gate.llm_model],
              "all": [cfg.glm.model, cfg.content_gate.llm_model]}[a.which]
    for model in wanted:
        client = OllamaClient(dataclasses.replace(cfg.glm, model=model, auto_pull=True,
                                                  host=cfg.content_gate.llm_host or cfg.glm.host))
        try:
            client.ensure_ready()
        except OcrUnavailable as e:
            print(f"Error: {e}")
            return 1
        print(f"Model {model} is ready on {client.base}.")
    return 0


def _cmd_ui(a: argparse.Namespace) -> int:
    app = Path(__file__).parent / "ui" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(a.port)]
    if a.headless:
        cmd += ["--server.headless", "true"]
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="docparse", description="Local document classification + parsing pipeline")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", help="Ollama OCR model (default glm-ocr:q8_0)")
        p.add_argument("--host", help="Ollama host (default http://localhost:11434)")

    p = sub.add_parser("parse", help="classify + parse documents")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--route", choices=["auto", "native", "ocr"], default="auto")
    p.add_argument("--workers", type=int, default=1, help="parallel GLM-OCR requests")
    p.add_argument("--force", action="store_true", help="ignore cache")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--no-classify", action="store_true", help="skip classification / ID fast path")
    p.add_argument("--no-escalate", action="store_true", help="never re-read weak ID cards with GLM-OCR")
    p.add_argument("--show-sensitive", action="store_true", help="print full Aadhaar/PAN/EPIC numbers")
    p.add_argument("--password", action="append", help="password for protected files (repeatable; never stored or logged)")
    p.add_argument("--password-file", help="file with one candidate password per line")
    p.add_argument("--policy", choices=["strict", "balanced", "permissive"], help="security policy")
    p.add_argument("--no-security", action="store_true", help="skip the security gate (not recommended)")
    p.add_argument("--no-content-gate", action="store_true", help="skip the 'is it a document' check")
    p.add_argument("--no-llm-judge", action="store_true", help="content gate: rules only, never ask a chat model")
    common(p)
    p.set_defaults(fn=_cmd_parse)

    p = sub.add_parser("scan", help="security check only (no parsing); exit code 1 if any file is refused")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--password", action="append")
    p.add_argument("--password-file")
    p.add_argument("--policy", choices=["strict", "balanced", "permissive"])
    p.set_defaults(fn=_cmd_scan)

    p = sub.add_parser("audit", help="inspect the tamper-evident upload log")
    p.add_argument("action", choices=["list", "show", "verify", "export", "head"])
    p.add_argument("target", nargs="?", help="attempt id (show) or output .csv (export)")
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--decision", help="allow | block | needs_password")
    p.add_argument("--verdict", help="clean | suspicious | malicious")
    p.add_argument("--text", help="filter by file name / hash")
    p.set_defaults(fn=_cmd_audit)

    p = sub.add_parser("fingerprint", help="learn / list generator fingerprints of genuine issuer documents")
    p.add_argument("action", choices=["learn", "list"])
    p.add_argument("file", nargs="?")
    p.add_argument("--issuer", default="", help="e.g. 'HDFC Bank'")
    p.add_argument("--doc-type", default="", help="bank_statement | salary_slip | ...")
    p.add_argument("--password", action="append")
    p.add_argument("--password-file")
    p.add_argument("-o", "--output", default=None)
    p.set_defaults(fn=_cmd_fingerprint)

    p = sub.add_parser("classify", help="only classify documents (fast, no extraction)")
    p.add_argument("files", nargs="+")
    common(p)
    p.set_defaults(fn=_cmd_classify)

    p = sub.add_parser("doctor", help="check dependencies, Ollama and model availability")
    p.add_argument("--deep", action="store_true", help="also load the RapidOCR models (triggers one-time setup)")
    p.add_argument("-o", "--output", default=None)
    common(p)
    p.set_defaults(fn=_cmd_doctor)

    p = sub.add_parser("pull-model", help="start Ollama if needed and pull the OCR model (and/or the judge model)")
    p.add_argument("--which", choices=["ocr", "judge", "all"], default="ocr")
    common(p)
    p.set_defaults(fn=_cmd_pull_model)

    p = sub.add_parser("ui", help="launch the Streamlit GUI")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--headless", action="store_true")
    p.set_defaults(fn=_cmd_ui)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
