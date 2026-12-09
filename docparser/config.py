"""Typed configuration. One dataclass per concern, composed into PipelineConfig."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field

OCR_PROMPT = """You are an expert document OCR engine. Extract ALL text and tables from this image.

CRITICAL RULES:
1. Preserve EXACT text, numbers, and dates. Do not paraphrase.
2. For tables: Use proper Markdown format with `|` separators and `|---|` header rows.
3. Maintain original reading order.
4. Output ONLY the extracted content in clean Markdown. No introductory text."""


@dataclass
class RoutingConfig:
    """How native / scanned / mixed PDFs are told apart (per page)."""
    force_route: str = "auto"            # auto | native | ocr
    min_chars_per_page: int = 50         # fewer text chars than this => page *may* be scanned
    scan_image_cover: float = 0.30       # ...and an image covers >= this fraction of the page
    garbled_ratio: float = 0.30          # text layer with >=30% junk chars => treat as scanned
    min_native_chars: int = 40           # native PDF result shorter than this => fall back to OCR


@dataclass
class GlmOcrConfig:
    """Heavy vision OCR (GLM-OCR through a local Ollama server) for complex documents."""
    model: str = "glm-ocr:q8_0"
    host: str = "http://localhost:11434"
    max_width: int = 1000                # px width sent to the model
    render_oversample: float = 2.0       # render at 2x then downsample (sharper small text)
    jpeg_quality: int = 75
    num_ctx: int = 8192
    num_predict: int = 4000
    temperature: float = 0.1
    keep_alive: str = "30m"              # keep the model loaded between pages / documents
    workers: int = 1                     # >1 only helps if Ollama has OLLAMA_NUM_PARALLEL>1
    retries: int = 2
    timeout: int = 600
    auto_start: bool = True              # start `ollama serve` if installed but not running
    auto_pull: bool = True               # pull the model if missing
    skip_blank_pages: bool = True
    save_page_images: bool = False       # keep the exact image sent to OCR (debugging)
    prompt: str = OCR_PROMPT


@dataclass
class FastOcrConfig:
    """Lightweight CPU OCR (RapidOCR) used for classification and simple ID cards."""
    enabled: bool = True
    render_width: int = 1600             # px width PDF pages are rendered at for RapidOCR
    max_side: int = 2200                 # images larger than this (longest side) are downscaled
    min_line_score: float = 0.35         # drop detections below this recognition confidence


@dataclass
class ClassifierConfig:
    enabled: bool = True
    sample_pages: int = 2                # pages read to decide the document type
    min_confidence: float = 0.55         # below this the type is reported as "unknown"
    id_max_pages: int = 4                # ID-card fast path only for documents up to this many pages
    escalate_to_glm: bool = True         # re-read an ID with GLM-OCR when fast extraction looks weak
    escalate_below: float = 0.70         # mean field confidence under this => escalate


DEFAULT_ALLOWED_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp",
                              ".xlsx", ".xls", ".xlsm", ".csv", ".tsv", ".docx", ".pptx", ".txt", ".md"]


@dataclass
class SecurityConfig:
    """Pre-upload safety gate: runs before anything is parsed, OCR'd or cached."""
    enabled: bool = True
    policy: str = "balanced"             # strict (block suspicious too) | balanced | permissive (warn only)
    allowed_extensions: list = field(default_factory=lambda: list(DEFAULT_ALLOWED_EXTENSIONS))
    max_file_mb: int = 100
    max_scan_mb: int = 64                # raw-byte signature scan covers at most this much of a file
    review_score: int = 25               # score >= this  -> suspicious
    block_score: int = 60                # score >= this  -> malicious
    # container / zip-bomb limits (OOXML = zip)
    max_zip_entries: int = 5000
    max_uncompressed_mb: int = 500
    max_ratio: float = 150.0             # uncompressed / compressed
    ratio_min_total_mb: float = 20.0     # ratio rule applies only above this total size
    # PDF / image limits
    max_pdf_pages: int = 2000
    max_pdf_objects: int = 250000
    max_image_megapixels: int = 120
    max_image_frames: int = 200
    # sandbox (isolated worker process)
    sandbox: bool = True
    sandbox_timeout_s: int = 90
    sandbox_memory_mb: int = 2048
    sandbox_cpu_s: int = 80
    # passwords
    try_empty_password: bool = True
    max_password_candidates: int = 20
    # reputation / AV
    clamav: bool = True                  # use ClamAV when installed
    blocklist_file: str = ""             # SHA-256 deny list (one per line); default <output>/_security/blocklist.txt
    auto_blocklist: bool = True          # remember hashes of blocked files
    skip_known_good: bool = True         # same hash + same gate version already allowed -> skip heavy stages
    retain_blocked: bool = False         # keep blocked files (renamed .quarantined) for investigation
    # provenance
    provenance: bool = True
    audit: bool = True


@dataclass
class ContentGateConfig:
    """'Is this really a document?' - blocks articles, essays, chapter summaries, blog/news text."""
    enabled: bool = True
    mode: str = "balanced"               # strict (known types / clearly structured only) | balanced | off
    sample_chars: int = 30000
    min_words: int = 8                   # fewer readable words than this => cannot judge from text
    known_type_min_confidence: float = 0.75
    known_type_max_prose: float = 0.60   # a confident classification still fails if the text is clearly prose
    block_prose_above: float = 0.60      # prose_score >= this and document_score low => not a document
    block_if_document_below: float = 0.40
    pass_document_above: float = 0.45    # document_score >= this and prose low => document
    pass_if_prose_below: float = 0.50
    uncertain_action: str = "allow"      # grey zone with no LLM verdict: allow (warn) | block
    use_llm: bool = True                 # consult a local chat model, grey zone only
    llm_model: str = "qwen2.5:3b"
    llm_host: str = ""                   # default: same Ollama server as GLM-OCR
    llm_timeout: int = 90
    llm_auto_pull: bool = False          # never download a model in the middle of an upload by default
    llm_sample_chars: int = 2000
    llm_min_confidence: float = 0.6
    llm_keep_alive: str = "5m"


@dataclass
class PipelineConfig:
    output_root: str = "parsed_output"
    use_cache: bool = True               # skip work if same file + same config was already processed
    verify: bool = True                  # run dual verification
    quiet_native_logs: bool = True       # silence DocVortex DEBUG spam
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    glm: GlmOcrConfig = field(default_factory=GlmOcrConfig)
    fast_ocr: FastOcrConfig = field(default_factory=FastOcrConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    content_gate: ContentGateConfig = field(default_factory=ContentGateConfig)

    # -- helpers -------------------------------------------------------------
    def cache_key(self) -> str:
        """Hash of every setting that can change the output. `host`/`timeout` etc. are excluded."""
        d = asdict(self)
        for noisy in ("host", "timeout", "retries", "workers", "auto_start", "auto_pull",
                      "keep_alive", "save_page_images"):
            d["glm"].pop(noisy, None)
        d.pop("output_root", None)
        d.pop("use_cache", None)
        d.pop("quiet_native_logs", None)
        d.pop("security", None)
        d["content_gate"].pop("llm_timeout", None)
        d["content_gate"].pop("llm_keep_alive", None)
        blob = json.dumps(d, sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

    def ocr_cache_key(self) -> str:
        """Hash of only the settings that change GLM-OCR page output (keeps the per-page cache stable)."""
        g = self.glm
        blob = json.dumps([g.model, g.max_width, g.render_oversample, g.jpeg_quality, g.num_ctx, g.num_predict,
                           g.temperature, g.skip_blank_pages, g.prompt])
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, blob: str) -> "PipelineConfig":
        d = json.loads(blob)

        def sec(klass, key):                       # unknown/missing keys are ignored: old saved configs keep loading
            valid = {f for f in klass.__dataclass_fields__}
            return klass(**{k: v for k, v in d.get(key, {}).items() if k in valid})

        return cls(
            output_root=d["output_root"], use_cache=d["use_cache"], verify=d["verify"],
            quiet_native_logs=d["quiet_native_logs"],
            routing=sec(RoutingConfig, "routing"), glm=sec(GlmOcrConfig, "glm"),
            fast_ocr=sec(FastOcrConfig, "fast_ocr"), classifier=sec(ClassifierConfig, "classifier"),
            security=sec(SecurityConfig, "security"), content_gate=sec(ContentGateConfig, "content_gate"),
        )

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Defaults, overridable with DOCPARSER_* environment variables."""
        cfg = cls()
        cfg.output_root = os.getenv("DOCPARSER_OUTPUT", cfg.output_root)
        cfg.glm.host = os.getenv("DOCPARSER_OLLAMA_HOST", os.getenv("OLLAMA_HOST", cfg.glm.host))
        if not cfg.glm.host.startswith("http"):
            cfg.glm.host = "http://" + cfg.glm.host
        cfg.glm.model = os.getenv("DOCPARSER_OCR_MODEL", cfg.glm.model)
        cfg.content_gate.llm_model = os.getenv("DOCPARSER_JUDGE_MODEL", cfg.content_gate.llm_model)
        cfg.security.policy = os.getenv("DOCPARSER_SECURITY_POLICY", cfg.security.policy)
        return cfg
