"""Environment checks shared by the CLI (`docparse doctor`) and the Streamlit sidebar."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import List

from docparser.config import PipelineConfig
from docparser.engines.ollama_client import OllamaClient, find_ollama_exe


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = False        # a failed required check means the app cannot work at all


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def run_checks(cfg: PipelineConfig, deep: bool = False) -> List[Check]:
    checks: List[Check] = []
    for mod, label, required, hint in [
        ("pypdfium2", "pypdfium2 (PDF rendering/profiling)", True, "uv sync"),
        ("PIL", "Pillow (images)", True, "uv sync"),
        ("requests", "requests (Ollama client)", True, "uv sync"),
        ("pdfplumber", "pdfplumber (native PDF fallback)", False, "uv sync"),
        ("pandas", "pandas (spreadsheet fallback)", False, "uv sync"),
        ("docvortex", "DocVortex (primary native parser)", False, "uv sync --extra docvortex"),
        ("streamlit", "Streamlit (GUI)", False, "uv sync"),
    ]:
        ok = _has(mod)
        checks.append(Check(label, ok, "installed" if ok else f"missing - run `{hint}`", required))

    rapid = _has("rapidocr") or _has("rapidocr_onnxruntime")
    checks.append(Check("RapidOCR (classifier / ID-card OCR)", rapid,
                        "installed" if rapid else "missing - scanned IDs cannot be classified; run `uv sync`"))

    if rapid and deep:
        # Instantiating the engine forces any one-time model setup to happen now, not on the first upload.
        from docparser.engines.fast_ocr import RapidOcrEngine
        from docparser.errors import FastOcrUnavailable
        try:
            RapidOcrEngine(cfg.fast_ocr)._load()
            checks.append(Check("RapidOCR models", True, "loaded"))
        except FastOcrUnavailable as e:
            checks.append(Check("RapidOCR models", False, str(e)))

    exe = find_ollama_exe()
    checks.append(Check("Ollama binary", bool(exe), exe or "not found - install from https://ollama.com"))
    client = OllamaClient(cfg.glm)
    up = client.is_up()
    checks.append(Check(f"Ollama server ({cfg.glm.host})", up,
                        "running" if up else "not running - it is started automatically when OCR is needed"))
    if up:
        has = client.has_model()
        checks.append(Check(f"GLM-OCR model ({cfg.glm.model})", has,
                            "available" if has else f"not pulled - run `docparse pull-model` (auto-pulled on first use)"))
    checks += security_checks(cfg)
    checks.append(judge_check(cfg))
    return checks


def security_checks(cfg: PipelineConfig) -> List[Check]:
    """Report how strong the safety net actually is on this machine."""
    from docparser.security.antivirus import clamav_available
    from docparser.security.sandbox import isolation_level
    out: List[Check] = []
    iso = isolation_level() if cfg.security.sandbox else "disabled"
    out.append(Check("Sandbox isolation", iso in ("bwrap", "netns"),
                     f"{iso}" + ("" if iso in ("bwrap", "netns") else
                                 " - resource limits and timeouts only, no network isolation (install bubblewrap on Linux)")))
    for mod, label, hint in [("pypdf", "pypdf (PDF structure inspection)", "uv sync"),
                             ("psutil", "psutil (sandbox memory watchdog)", "uv sync"),
                             ("msoffcrypto", "msoffcrypto-tool (password-protected Office files)", "uv sync --extra office-crypto")]:
        ok = _has(mod)
        out.append(Check(label, ok, "installed" if ok else f"missing - run `{hint}`"))
    av = clamav_available()
    out.append(Check("ClamAV (signature scanning)", bool(av), av or "not installed - optional, adds signature-based detection"))
    return out


def judge_check(cfg: PipelineConfig) -> Check:
    g = cfg.content_gate
    if not (g.enabled and g.use_llm):
        return Check("Content-gate chat model", True, "disabled - rules only")
    import dataclasses
    client = OllamaClient(dataclasses.replace(cfg.glm, host=g.llm_host or cfg.glm.host, model=g.llm_model))
    if not client.is_up():
        return Check(f"Content-gate chat model ({g.llm_model})", False, "Ollama not running - rules + fallback policy apply")
    ok = client.has_model()
    return Check(f"Content-gate chat model ({g.llm_model})", ok,
                 "available" if ok else "not pulled - run `docparse pull-model --which judge` (optional; only used for borderline texts)")
