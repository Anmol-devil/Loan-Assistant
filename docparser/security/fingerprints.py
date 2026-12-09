"""Generator taxonomy + learned issuer fingerprints.

The built-in table is deliberately GENERIC (what kind of software produced the file). It does not claim to
know any particular bank's or department's internal generator string - those are learned from genuine
documents you provide:   docparse fingerprint learn genuine.pdf --issuer "Some Bank" --doc-type bank_statement
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# (regex, family, category) - first match wins, so specific entries come before generic ones.
# categories: report_engine | office_suite | editor | image_editor | converter | scanner | camera | os_print
GENERATORS: List[Tuple[str, str, str]] = [
    # tamper-prone general PDF editors / online tools
    (r"ilovepdf|i love pdf", "iLovePDF", "editor"), (r"smallpdf", "Smallpdf", "editor"),
    (r"sejda", "Sejda", "editor"), (r"pdfescape", "PDFescape", "editor"), (r"pdf-?xchange", "PDF-XChange", "editor"),
    (r"foxit.*(phantom|editor|reader)|phantompdf", "Foxit", "editor"), (r"nitro", "Nitro PDF", "editor"),
    (r"pdfelement|wondershare", "PDFelement", "editor"), (r"pdf24", "PDF24", "editor"), (r"online2pdf", "Online2PDF", "editor"),
    (r"pdffiller", "pdfFiller", "editor"), (r"dochub", "DocHub", "editor"), (r"soda ?pdf", "Soda PDF", "editor"),
    (r"canva", "Canva", "editor"), (r"pdftk", "pdftk", "editor"), (r"pdfsam", "PDFsam", "editor"),
    (r"master pdf", "Master PDF Editor", "editor"), (r"pdfill", "PDFill", "editor"), (r"xodo", "Xodo", "editor"),
    (r"acrobat(?! scan)", "Adobe Acrobat", "editor"),
    # image editors
    (r"photoshop|adobe illustrator|indesign", "Adobe creative suite", "image_editor"),
    (r"gimp|snapseed|picsart|pixlr|lightroom|paint\.net|photoscape|fotor|facetune|affinity|coreldraw|inkscape|krita|pixelmator",
     "Image editor", "image_editor"),
    # scanners (apps and hardware)
    (r"camscanner|adobe scan|genius scan|scanner pro|turboscan|tiny scanner|office lens|microsoft lens|notebloc|scanbot|clear scanner",
     "Scanning app", "scanner"),
    (r"\b(canon|epson|hp (scan|officejet|laserjet)|xerox|brother|kyocera|ricoh|konica|sharp|fujitsu|scansnap|lexmark|abbyy)\b",
     "Scanner/MFP", "scanner"),
    # system-generated report engines (what banks, payroll and portals typically use)
    (r"jasper|ireport", "JasperReports", "report_engine"), (r"itext", "iText", "report_engine"),
    (r"apache fop|\bfop\b", "Apache FOP", "report_engine"), (r"crystal", "Crystal Reports", "report_engine"),
    (r"bi publisher|xml publisher|oracle", "Oracle BI Publisher", "report_engine"),
    (r"reporting services|ssrs|telerik|devexpress|syncfusion|grapecity|componentone", "Reporting suite", "report_engine"),
    (r"reportlab", "ReportLab", "report_engine"), (r"wkhtmltopdf|prince|weasyprint|dompdf|mpdf|tcpdf|fpdf|pdfkit|pdflib|"
                                                  r"pdfbox|openpdf|pdfsharp|aspose|ironpdf|pdf-lib|pdfmake|puppeteer|headless", "PDF library",
     "report_engine"),
    (r"adobe pdf library", "Adobe PDF Library", "report_engine"),
    (r"skia/pdf|chrome|chromium", "Chrome/Skia print", "converter"), (r"\bqt\b|cairo|poppler|ghostscript|pdfium", "Rendering library", "converter"),
    (r"quartz pdfcontext|macos|mac os x", "macOS print", "os_print"), (r"microsoft.*print to pdf|print to pdf", "Print to PDF", "os_print"),
    # office suites
    (r"microsoft.{0,3} ?(word|excel|powerpoint)|\bword\b|\bexcel\b|powerpoint", "Microsoft Office", "office_suite"),
    (r"libreoffice|openoffice|\bwriter\b|\bcalc\b", "LibreOffice", "office_suite"), (r"wps", "WPS Office", "office_suite"),
    (r"google docs|google sheets|docs renderer", "Google Workspace", "office_suite"),
    (r"\bpages\b|\bnumbers\b|\bkeynote\b", "Apple iWork", "office_suite"),
]
_COMPILED = [(re.compile(rx, re.I), fam, cat) for rx, fam, cat in GENERATORS]


def classify_generator(*strings: Optional[str]) -> Tuple[str, str]:
    """-> (family, category) from producer/creator/software strings; ('', 'unknown') if nothing matches."""
    blob = " | ".join(s for s in strings if s)
    for rx, fam, cat in _COMPILED:
        if rx.search(blob):
            return fam, cat
    return "", "unknown"


def normalize_gen(s: Optional[str]) -> str:
    """Lower-case, drop version numbers / copyright tails so 'iText 5.5.13 (c) 2000-2018' == 'itext'."""
    if not s:
        return ""
    s = re.sub(r"\(.*?\)", " ", s.lower())
    s = re.sub(r"v?\d+(\.\d+)*", " ", s)
    s = re.sub(r"[^a-z]+", " ", s)
    return " ".join(s.split())


class LearnedFingerprints:
    """JSON store of generator traits from documents the user vouches for."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def _load(self) -> List[Dict[str, Any]]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def add(self, prov: Dict[str, Any], issuer: str, doc_type: str = "") -> Dict[str, Any]:
        rec = {"issuer": issuer, "doc_type": doc_type, "kind": prov.get("kind", ""),
               "producer": normalize_gen(prov.get("producer")), "creator": normalize_gen(prov.get("creator")),
               "software": normalize_gen(prov.get("software")), "pdf_version": prov.get("pdf_version", ""),
               "category": prov.get("generator_category", ""), "learned_at": datetime.now().isoformat(timespec="seconds")}
        if not (rec["producer"] or rec["creator"] or rec["software"]):
            raise ValueError("This file carries no producer/creator/software metadata, so there is nothing to learn.")
        data = self._load()
        data = [d for d in data if not all(d.get(k) == rec[k] for k in ("issuer", "doc_type", "kind", "producer", "creator", "software"))]
        data.append(rec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return rec

    def all(self) -> List[Dict[str, Any]]:
        return self._load()

    def match(self, prov: Dict[str, Any], doc_type: str = "") -> Dict[str, Any]:
        """Best learned issuer for these traits. -> {matched, issuer, score, candidates_for_type}."""
        recs = [r for r in self._load() if r.get("kind") == prov.get("kind")]
        cand = [r for r in recs if not doc_type or not r.get("doc_type") or r["doc_type"] == doc_type]
        mine = {k: normalize_gen(prov.get(k)) for k in ("producer", "creator", "software")}
        best: Tuple[float, Optional[Dict[str, Any]]] = (0.0, None)
        for r in cand:
            parts = [(0.5, r["producer"], mine["producer"]), (0.3, r["creator"], mine["creator"]),
                     (0.2, r["software"], mine["software"])]
            weight = sum(w for w, a, _ in parts if a)
            score = sum(w for w, a, b in parts if a and a == b) / weight if weight else 0.0
            if score > best[0]:
                best = (score, r)
        return {"matched": best[0] >= 0.7, "issuer": best[1]["issuer"] if best[1] and best[0] >= 0.7 else "",
                "score": round(best[0], 2), "candidates_for_type": len(cand)}
