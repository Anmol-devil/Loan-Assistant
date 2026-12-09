"""Reputation checks: local SHA-256 deny list and (optional) ClamAV. Both fully local."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Set

from docparser.security.models import Finding


def load_denylist(path: Path) -> Set[str]:
    try:
        return {ln.split("#")[0].strip().lower() for ln in path.read_text(encoding="utf-8").splitlines()
                if re.match(r"^[0-9a-fA-F]{64}", ln.strip())}
    except OSError:
        return set()


def add_to_denylist(path: Path, sha256: str, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if sha256.lower() in load_denylist(path):
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{sha256.lower()}  # {note[:100]}\n")


def clamav_available() -> Optional[str]:
    return shutil.which("clamdscan") or shutil.which("clamscan")


def clamav_scan(path: Path, timeout: int = 120) -> List[Finding]:
    exe = clamav_available()
    if not exe:
        return [Finding("av.unavailable", "info", "No ClamAV installed - signature scanning skipped",
                        "Install ClamAV (clamd) for signature-based malware detection.", "payload", advisory=True)]
    cmd = [exe, "--no-summary"] + (["--fdpass"] if exe.endswith("clamdscan") else []) + [str(path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return [Finding("av.timeout", "low", "ClamAV scan timed out", "", "payload", advisory=True)]
    except Exception as e:
        return [Finding("av.error", "low", "ClamAV could not run", str(e)[:150], "payload", advisory=True)]
    if r.returncode == 1:
        sig = re.search(r": (.+) FOUND", r.stdout)
        return [Finding("av.detected", "critical", "Antivirus signature match (ClamAV)", sig.group(1) if sig else "", "payload")]
    if r.returncode == 0:
        return [Finding("av.clean", "info", "ClamAV: no signature match", "", "payload", advisory=True)]
    return [Finding("av.error", "low", "ClamAV reported an error", (r.stderr or r.stdout)[:150], "payload", advisory=True)]
