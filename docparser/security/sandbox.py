"""Runs worker.py in an isolated child process and returns its facts.

Containment layers (the achieved level is reported as `isolation`):
  * separate interpreter in isolated mode (`-I`), empty temp cwd, scrubbed environment (no proxies/secrets)
  * bubblewrap (read-only filesystem, no network, own PID/IPC namespaces)  OR  an unprivileged network
    namespace (`unshare -rn`)  when the OS allows it - both are probed once, never assumed
  * RLIMIT_CPU / RLIMIT_AS / RLIMIT_FSIZE / no core dumps (applied by the worker itself, POSIX)
  * cross-platform memory watchdog (psutil, if installed) + hard wall-clock timeout
  * own process group, killed as a unit; stdout/stderr read with a hard cap
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from docparser.config import SecurityConfig
from docparser.security.signatures import PAYLOAD_PATTERNS

WORKER = Path(__file__).with_name("worker.py")
OUT_CAP = 8 << 20


@dataclass
class SandboxResult:
    ok: bool = False
    facts: Dict[str, Any] = field(default_factory=dict)
    crashed: bool = False
    timed_out: bool = False
    oom: bool = False
    returncode: Optional[int] = None
    detail: str = ""
    seconds: float = 0.0
    isolation: str = "none"


_probe_cache: Dict[str, str] = {}


def _probe(prefix: List[str]) -> bool:
    try:
        return subprocess.run(prefix + ["true"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def isolation_level() -> str:
    """bwrap | netns | limits-only (POSIX) | timeout-only (Windows)."""
    if "v" in _probe_cache:
        return _probe_cache["v"]
    level = "timeout-only" if os.name == "nt" else "limits-only"
    if sys.platform.startswith("linux"):
        if shutil.which("bwrap") and _probe(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-all", "--die-with-parent"]):
            level = "bwrap"
        elif shutil.which("unshare") and _probe(["unshare", "-rn", "--"]):
            level = "netns"
    _probe_cache["v"] = level
    return level


def _prefix(level: str, rw_dirs: List[str]) -> List[str]:
    if level == "bwrap":
        cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/dev/shm",
               "--unshare-all", "--die-with-parent", "--new-session"]
        for d in rw_dirs:
            cmd += ["--bind", d, d]
        return cmd + ["--"]
    if level == "netns":
        return ["unshare", "-rn", "--"]
    return []


def _scrubbed_env() -> Dict[str, str]:
    env = {"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONHASHSEED": "0"}
    for k in ("SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP", "HOME", "LD_LIBRARY_PATH", "VIRTUAL_ENV"):
        if k in os.environ and (os.name == "nt" or k in ("LD_LIBRARY_PATH",)):
            env[k] = os.environ[k]
    return env


def _kill(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            try:
                import psutil
                for c in psutil.Process(proc.pid).children(recursive=True):
                    c.kill()
            except Exception:
                pass
            proc.kill()
    except Exception:
        pass


def _read_capped(stream, buf: List[bytes], cap: int, proc: subprocess.Popen, flag: Dict[str, bool]) -> None:
    total = 0
    while True:
        b = stream.read(65536)
        if not b:
            return
        total += len(b)
        if total > cap:
            flag["overflow"] = True
            _kill(proc)
            return
        buf.append(b)


class Sandbox:
    def __init__(self, cfg: SecurityConfig, work_root: Path):
        self.cfg = cfg
        self.work_root = Path(work_root)

    def inspect(self, path: Path, *, passwords: Optional[List[str]] = None, decrypt_to: Optional[Path] = None
                ) -> SandboxResult:
        cfg = self.cfg
        level = isolation_level()
        # the worker runs in its own temp cwd: every path handed to it must be absolute
        path = Path(path).resolve()
        decrypt_to = Path(decrypt_to).resolve() if decrypt_to else None
        self.work_root = Path(self.work_root).resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix="sbx_", dir=self.work_root)
        req = {
            "path": str(path), "passwords": list(passwords or [])[: cfg.max_password_candidates],
            "decrypt_to": str(decrypt_to) if decrypt_to else None,
            "limits": {"max_pdf_objects": cfg.max_pdf_objects, "max_pdf_pages": cfg.max_pdf_pages,
                       "max_zip_entries": cfg.max_zip_entries, "max_image_megapixels": cfg.max_image_megapixels,
                       "max_image_frames": cfg.max_image_frames, "rlimit_cpu": cfg.sandbox_cpu_s,
                       "rlimit_as_mb": cfg.sandbox_memory_mb, "rlimit_fsize_mb": cfg.max_file_mb * 2 + 16},
            "patterns": [list(p) for p in PAYLOAD_PATTERNS],
        }
        rw = [tmp] + ([str(Path(decrypt_to).parent)] if decrypt_to else [])
        cmd = _prefix(level, rw) + [sys.executable, "-I", str(WORKER)]
        t0 = time.perf_counter()
        res = SandboxResult(isolation=level)
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    cwd=tmp, env=_scrubbed_env(), start_new_session=(os.name == "posix"),
                                    creationflags=(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0))
        except Exception as e:
            shutil.rmtree(tmp, ignore_errors=True)
            res.detail = f"could not start sandbox: {type(e).__name__}: {e}"
            return res

        out_b: List[bytes] = []
        err_b: List[bytes] = []
        flag: Dict[str, bool] = {}
        threads = [threading.Thread(target=_read_capped, args=(proc.stdout, out_b, OUT_CAP, proc, flag), daemon=True),
                   threading.Thread(target=_read_capped, args=(proc.stderr, err_b, 1 << 20, proc, flag), daemon=True)]
        for t in threads:
            t.start()
        stop = threading.Event()
        wd = threading.Thread(target=self._watchdog, args=(proc, stop, flag), daemon=True)
        wd.start()
        try:
            proc.stdin.write(json.dumps(req).encode())
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=cfg.sandbox_timeout_s)
        except subprocess.TimeoutExpired:
            res.timed_out = True
            _kill(proc)
            proc.wait()
        finally:
            stop.set()
            for t in threads:
                t.join(timeout=5)
            shutil.rmtree(tmp, ignore_errors=True)

        res.seconds = round(time.perf_counter() - t0, 2)
        res.returncode = proc.returncode
        stderr = b"".join(err_b).decode("utf-8", "replace")[-400:]
        if flag.get("oom"):
            res.oom = True
        if flag.get("overflow"):
            res.crashed, res.detail = True, "worker produced excessive output"
        elif res.timed_out:
            res.detail = f"worker exceeded {cfg.sandbox_timeout_s}s"
        elif proc.returncode in (-signal.SIGXCPU,) if os.name == "posix" else False:
            res.timed_out, res.detail = True, "worker exceeded its CPU limit"
        elif proc.returncode != 0:
            res.crashed = True
            res.detail = f"worker died (exit {proc.returncode}): {stderr.strip()[-200:]}"
        raw = b"".join(out_b).strip()
        if raw:
            try:
                res.facts = json.loads(raw.splitlines()[-1])
                res.ok = proc.returncode == 0 and not res.timed_out
                if res.facts.get("memory_error"):
                    res.oom = True
            except ValueError:
                res.crashed = True
                res.detail = res.detail or "worker returned unreadable output"
        elif proc.returncode == 0 and not res.timed_out:
            res.crashed, res.detail = True, "worker returned no output"
        return res

    def _watchdog(self, proc: subprocess.Popen, stop: threading.Event, flag: Dict[str, bool]) -> None:
        try:
            import psutil
            p = psutil.Process(proc.pid)
        except Exception:
            return
        limit = self.cfg.sandbox_memory_mb * (1 << 20) * 1.25
        while not stop.wait(0.05):
            try:
                rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
            except Exception:
                return
            if rss > limit:
                flag["oom"] = True
                _kill(proc)
                return
