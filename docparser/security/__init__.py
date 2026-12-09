"""Pre-upload safety gate. See docs/SECURITY_DESIGN.md."""
from docparser.security.audit import AuditLog
from docparser.security.fingerprints import LearnedFingerprints
from docparser.security.intake import GATE_VERSION, SecureIntake
from docparser.security.models import Finding, ScanReport

__all__ = ["AuditLog", "Finding", "GATE_VERSION", "LearnedFingerprints", "ScanReport", "SecureIntake"]
