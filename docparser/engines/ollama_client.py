"""Minimal Ollama REST client (no `ollama` python package needed)."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from docparser.config import GlmOcrConfig
from docparser.errors import OcrUnavailable

log = logging.getLogger(__name__)


def find_ollama_exe() -> Optional[str]:
    return shutil.which("ollama") or ("/usr/local/bin/ollama" if os.path.exists("/usr/local/bin/ollama") else None)


class OllamaClient:
    def __init__(self, cfg: GlmOcrConfig, log_dir: Optional[Path] = None):
        import requests
        self.cfg = cfg
        self.base = cfg.host.rstrip("/")
        self.http = requests.Session()
        self.log_dir = log_dir or Path("parsed_output") / "ollama_logs"
        self._ready = False
        self._lock = threading.Lock()

    # -- server / model lifecycle -------------------------------------------
    def is_up(self) -> bool:
        try:
            return self.http.get(f"{self.base}/api/version", timeout=3).ok
        except Exception:
            return False

    def list_models(self) -> set:
        try:
            data = self.http.get(f"{self.base}/api/tags", timeout=10).json()
        except Exception:
            return set()
        return {m.get("name", "") for m in data.get("models", [])}

    def has_model(self) -> bool:
        names = self.list_models()
        want = self.cfg.model
        return want in names or f"{want}:latest" in names

    def _start_server(self) -> None:
        exe = find_ollama_exe()
        if not exe:
            raise OcrUnavailable("Ollama is not installed. Install it from https://ollama.com, then retry.")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        logf = open(self.log_dir / "ollama.log", "ab")
        subprocess.Popen([exe, "serve"], stdout=logf, stderr=logf, start_new_session=True)
        for _ in range(30):
            time.sleep(1)
            if self.is_up():
                return
        raise OcrUnavailable(f"Started `ollama serve` but it did not become ready. See {self.log_dir / 'ollama.log'}")

    def pull_model(self, progress=None) -> None:
        log.info("Pulling OCR model %s (first run only, can take several minutes)...", self.cfg.model)
        with self.http.post(f"{self.base}/api/pull", json={"model": self.cfg.model, "stream": True},
                            stream=True, timeout=None) as r:
            if not r.ok:
                raise OcrUnavailable(f"Could not pull model {self.cfg.model}: HTTP {r.status_code} {r.text[:200]}")
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("error"):
                    raise OcrUnavailable(f"Model pull failed: {msg['error']}")
                if progress:
                    progress(msg)

    def ensure_ready(self) -> None:
        with self._lock:
            if self._ready:
                return
            if not self.is_up():
                if not self.cfg.auto_start:
                    raise OcrUnavailable(f"Ollama is not running at {self.base}.")
                log.info("Starting Ollama server...")
                self._start_server()
            if not self.has_model():
                if not self.cfg.auto_pull:
                    raise OcrUnavailable(f"Model {self.cfg.model} is not installed (`ollama pull {self.cfg.model}`).")
                self.pull_model()
                if not self.has_model():
                    raise OcrUnavailable(f"Model {self.cfg.model} still not available after pull.")
            self._ready = True

    # -- inference -----------------------------------------------------------
    def ocr_image(self, image_b64: str) -> Tuple[str, Dict[str, Any]]:
        c = self.cfg
        payload = {
            "model": c.model,
            "stream": False,
            "keep_alive": c.keep_alive,
            "messages": [{"role": "user", "content": c.prompt, "images": [image_b64]}],
            "options": {"temperature": c.temperature, "num_predict": c.num_predict, "num_ctx": c.num_ctx},
        }
        last: Optional[Exception] = None
        for attempt in range(c.retries + 1):
            try:
                r = self.http.post(f"{self.base}/api/chat", json=payload, timeout=c.timeout)
                if r.status_code == 404:
                    raise OcrUnavailable(f"Model {c.model} not found on the Ollama server.")
                if r.status_code >= 500:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                data = r.json()
                return data["message"]["content"], {
                    "truncated": data.get("done_reason") == "length",
                    "attempts": attempt + 1,
                }
            except OcrUnavailable:
                raise
            except Exception as e:
                last = e
                if attempt < c.retries:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"OCR request failed after {c.retries + 1} attempts: {last}")


def install_ollama_linux() -> None:
    """Optional one-time helper for Linux/Colab. On macOS/Windows install from https://ollama.com."""
    subprocess.run("apt-get update -qq && apt-get install -y -qq zstd", shell=True, check=False)
    if not find_ollama_exe():
        subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
