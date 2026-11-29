"""
ocr_engines.py - LOCAL-ONLY, pluggable OCR layer for the Loan Assistant.

Nothing in this file calls an LLM or any web API. Every engine runs on the machine that runs the
code (CPU is fine; a GPU is used automatically by the engines that support it). Model weights are
downloaded once on first use by Paddle/docTR/EasyOCR - pre-download them if the machine is air-gapped.

Engines (all free / open source), used only if installed:
    rapidocr   - ONNX, light and fast          pip install rapidocr_onnxruntime
    tesseract  - classic LSTM OCR              apt install tesseract-ocr (+ tesseract-ocr-hin) ; pip install pytesseract
    paddleocr  - PP-OCR, very accurate         pip install paddlepaddle paddleocr
    doctr      - Mindee docTR (PyTorch)        pip install "python-doctr[torch]"
    easyocr    - EasyOCR, English + Hindi      pip install easyocr

Modes:
    fast      one engine (RapidOCR), one image variant
    accurate  best single engine available (Paddle > docTR > Rapid), cleaned image
    max       EVERY installed engine on several cleaned image variants, merged by weighted voting
              (slow - minutes for a long statement - but this is where the accuracy comes from)
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

Span = Dict[str, Any]   # {"text", "bbox":[x0,y0,x1,y1], "conf":0..1, "engine":str, "cx", "cy"}

ENGINE_WEIGHT = {"paddleocr": 1.00, "doctr": 0.95, "rapidocr": 0.85, "easyocr": 0.80, "tesseract": 0.70}
ENGINE_PRIORITY_ACCURATE = ["paddleocr", "doctr", "rapidocr", "easyocr", "tesseract"]

# small helpers
def _cv2():
    try:
        import cv2
        return cv2
    except Exception:
        return None


def _mk_span(text: str, x0: float, y0: float, x1: float, y1: float, conf: float, engine: str) -> Optional[Span]:
    text = (text or "").strip()
    if not text:
        return None
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    return {
        "text": text,
        "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)],
        "conf": round(max(0.0, min(1.0, float(conf))), 4),
        "engine": engine,
        "cx": round((x0 + x1) / 2.0, 2),
        "cy": round((y0 + y1) / 2.0, 2),
    }


def _poly_to_box(poly) -> Tuple[float, float, float, float]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def words_to_cells(words: List[Span], engine: str, gap_factor: float = 1.1) -> List[Span]:
    """Word-level OCR output -> cell-level spans (merge words on one line while the horizontal gap is
    small). Makes Tesseract / docTR output comparable with the line/cell-level output of the other engines."""
    if not words:
        return []
    heights = sorted(w["bbox"][3] - w["bbox"][1] for w in words)
    med_h = max(4.0, heights[len(heights) // 2])
    rows: List[List[Span]] = []
    for w in sorted(words, key=lambda s: s["cy"]):
        for r in rows:
            if abs(w["cy"] - (sum(x["cy"] for x in r) / len(r))) <= 0.6 * med_h:
                r.append(w)
                break
        else:
            rows.append([w])
    cells: List[Span] = []
    for r in rows:
        r.sort(key=lambda s: s["bbox"][0])
        cur = [r[0]]
        for w in r[1:]:
            gap = w["bbox"][0] - cur[-1]["bbox"][2]
            if gap <= gap_factor * med_h:
                cur.append(w)
            else:
                cells.append(_merge_group(cur, engine))
                cur = [w]
        cells.append(_merge_group(cur, engine))
    return [c for c in cells if c]


def _merge_group(group: List[Span], engine: str) -> Optional[Span]:
    text = " ".join(g["text"] for g in group)
    conf = sum(g["conf"] for g in group) / len(group)
    return _mk_span(text,
                    min(g["bbox"][0] for g in group), min(g["bbox"][1] for g in group),
                    max(g["bbox"][2] for g in group), max(g["bbox"][3] for g in group), conf, engine)


# ----------------------------------------------------------------------------------------------
# image pre-processing (OpenCV if present, otherwise PIL only)
# ----------------------------------------------------------------------------------------------
def estimate_skew_angle(gray: np.ndarray, max_angle: float = 8.0, step: float = 0.5) -> float:
    """Projection-profile skew estimate in degrees (positive = text runs downhill to the right)."""
    cv2 = _cv2()
    if cv2 is None:
        return 0.0
    h, w = gray.shape[:2]
    scale = 900.0 / max(h, w) if max(h, w) > 900 else 1.0
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else gray
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if binary.sum() < 255 * 200:        # (almost) blank page
        return 0.0
    best_angle, best_score = 0.0, -1.0
    hh, ww = binary.shape[:2]
    center = (ww / 2.0, hh / 2.0)
    for angle in np.arange(-max_angle, max_angle + 1e-6, step):
        m = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rot = cv2.warpAffine(binary, m, (ww, hh), flags=cv2.INTER_NEAREST, borderValue=0)
        score = float(np.var(rot.sum(axis=1)))
        if score > best_score:
            best_score, best_angle = score, float(angle)
    return best_angle


def rotate_keep_size(rgb: np.ndarray, angle: float) -> np.ndarray:
    cv2 = _cv2()
    if cv2 is None or abs(angle) < 0.2:
        return rgb
    h, w = rgb.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def make_variant(rgb: np.ndarray, variant: str) -> np.ndarray:
    """variant: 'color' (untouched) | 'normalized' (shadow removal + CLAHE) | 'binary' (adaptive threshold)."""
    cv2 = _cv2()
    if cv2 is None or variant == "color":
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if variant == "normalized":
        bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 21)   # estimate paper / shadow
        norm = cv2.divide(gray, bg, scale=255)
        norm = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(norm)
        return cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    if variant == "binary":
        den = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
        th = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 11)
        return cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)
    return rgb


def upscale_for_ocr(rgb: np.ndarray, target_long_side: int = 2400, max_scale: float = 3.0,
                    only_below: int = 1800) -> Tuple[np.ndarray, float]:
    """Genuinely low-resolution inputs (phone thumbnails, small scans) are upscaled: small digits are what OCR
    gets wrong. Normal 200-DPI pages are left alone (a tiny 1.03x rescale made RapidOCR lose a whole line in
    testing), and nothing is ever shrunk (the old code shrank every page to 1500px wide)."""
    cv2 = _cv2()
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if cv2 is None or long_side >= only_below:
        return rgb, 1.0
    scale = min(max_scale, target_long_side / float(long_side))
    out = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return out, scale


def scale_by(rgb: np.ndarray, factor: float) -> Tuple[np.ndarray, float]:
    cv2 = _cv2()
    if cv2 is None or abs(factor - 1.0) < 1e-3:
        return rgb, 1.0
    h, w = rgb.shape[:2]
    return cv2.resize(rgb, (int(w * factor), int(h * factor)), interpolation=cv2.INTER_CUBIC), factor


# ----------------------------------------------------------------------------------------------
# engines
# ----------------------------------------------------------------------------------------------
class OCREngine:
    name = "base"

    def available(self) -> bool:
        return False

    def run(self, rgb: np.ndarray) -> List[Span]:
        raise NotImplementedError


class RapidOCREngine(OCREngine):
    name = "rapidocr"

    def __init__(self):
        self._engine = None
        self._kind = None
        self._tried = False

    def _load(self):
        if self._tried:
            return
        self._tried = True
        try:
            from rapidocr_onnxruntime import RapidOCR
            self._engine, self._kind = RapidOCR(), "v1"
            return
        except Exception:
            pass
        try:
            from rapidocr import RapidOCR      # rapidocr >= 2
            self._engine, self._kind = RapidOCR(), "v2"
            return
        except Exception:
            pass
        try:
            from ocr_compat import get_ocr_engine   # your existing wrapper, last resort
            self._engine, self._kind = get_ocr_engine(), "compat"
        except Exception:
            self._engine = None

    def available(self) -> bool:
        self._load()
        return self._engine is not None

    def run(self, rgb: np.ndarray) -> List[Span]:
        self._load()
        spans: List[Span] = []
        if self._engine is None:
            return spans
        bgr = rgb[:, :, ::-1].copy()
        if self._kind == "v1":
            result, _ = self._engine(bgr)
            for item in result or []:
                box, text, conf = item[0], item[1], item[2]
                s = _mk_span(text, *_poly_to_box(box), float(conf), self.name)
                if s:
                    spans.append(s)
        elif self._kind == "v2":
            out = self._engine(bgr)
            boxes = getattr(out, "boxes", None)
            txts = getattr(out, "txts", None)
            scores = getattr(out, "scores", None)
            if boxes is not None and txts is not None:
                for b, t, sc in zip(boxes, txts, scores if scores is not None else [0.8] * len(txts)):
                    s = _mk_span(t, *_poly_to_box(b), float(sc), self.name)
                    if s:
                        spans.append(s)
        else:   # ocr_compat.get_ocr_engine() - same call convention as RapidOCR v1
            try:
                result, _ = self._engine(bgr)
                for item in result or []:
                    s = _mk_span(item[1], *_poly_to_box(item[0]), float(item[2]), self.name)
                    if s:
                        spans.append(s)
            except Exception as exc:
                logger.warning("ocr_compat engine failed: %s", exc)
        return spans


class TesseractEngine(OCREngine):
    name = "tesseract"

    def __init__(self, psm: int = 6):
        self.psm = psm
        self._lang = None

    def available(self) -> bool:
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def _lang_string(self) -> str:
        if self._lang is None:
            import pytesseract
            try:
                langs = set(pytesseract.get_languages(config=""))
            except Exception:
                langs = {"eng"}
            self._lang = "eng+hin" if {"eng", "hin"} <= langs else "eng"   # Hindi helps on Aadhaar
        return self._lang

    def run(self, rgb: np.ndarray) -> List[Span]:
        import pytesseract
        from pytesseract import Output
        data = pytesseract.image_to_data(
            Image.fromarray(rgb), lang=self._lang_string(),
            config=f"--oem 1 --psm {self.psm} -c preserve_interword_spaces=1",
            output_type=Output.DICT,
        )
        words: List[Span] = []
        for i, txt in enumerate(data["text"]):
            txt = (txt or "").strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if not txt or conf < 0:
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            s = _mk_span(txt, x, y, x + w, y + h, conf / 100.0, self.name)
            if s:
                words.append(s)
        return words_to_cells(words, self.name)


class PaddleOCREngine(OCREngine):
    """UNTESTED adapter (written against the documented 2.x and 3.x APIs)."""
    name = "paddleocr"

    def __init__(self):
        self._ocr = None
        self._tried = False
        self._v3 = False

    def available(self) -> bool:
        if self._tried:
            return self._ocr is not None
        self._tried = True
        try:
            import paddleocr
            self._v3 = int(str(getattr(paddleocr, "__version__", "2")).split(".")[0]) >= 3
            if self._v3:
                self._ocr = paddleocr.PaddleOCR(lang="en", use_textline_orientation=True)
            else:
                self._ocr = paddleocr.PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        except Exception as exc:
            logger.info("PaddleOCR unavailable: %s", exc)
            self._ocr = None
        return self._ocr is not None

    def run(self, rgb: np.ndarray) -> List[Span]:
        spans: List[Span] = []
        bgr = rgb[:, :, ::-1].copy()
        if self._v3:
            for res in self._ocr.predict(bgr):
                data = res if isinstance(res, dict) else getattr(res, "json", {}).get("res", {})
                polys = data.get("rec_polys") or data.get("dt_polys") or []
                for poly, txt, sc in zip(polys, data.get("rec_texts", []), data.get("rec_scores", [])):
                    s = _mk_span(txt, *_poly_to_box(poly), float(sc), self.name)
                    if s:
                        spans.append(s)
        else:
            out = self._ocr.ocr(bgr, cls=True)
            for page in out or []:
                for line in page or []:
                    box, (txt, sc) = line[0], line[1]
                    s = _mk_span(txt, *_poly_to_box(box), float(sc), self.name)
                    if s:
                        spans.append(s)
        return spans


class DocTREngine(OCREngine):
    """UNTESTED adapter (docTR documented export format)."""
    name = "doctr"

    def __init__(self):
        self._model = None
        self._tried = False

    def available(self) -> bool:
        if self._tried:
            return self._model is not None
        self._tried = True
        try:
            from doctr.models import ocr_predictor
            self._model = ocr_predictor(det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", pretrained=True)
        except Exception as exc:
            logger.info("docTR unavailable: %s", exc)
            self._model = None
        return self._model is not None

    def run(self, rgb: np.ndarray) -> List[Span]:
        h, w = rgb.shape[:2]
        exported = self._model([rgb]).export()
        words: List[Span] = []
        for page in exported.get("pages", []):
            for block in page.get("blocks", []):
                for line in block.get("lines", []):
                    for wd in line.get("words", []):
                        (x0, y0), (x1, y1) = wd["geometry"]
                        s = _mk_span(wd["value"], x0 * w, y0 * h, x1 * w, y1 * h, wd.get("confidence", 0.8), self.name)
                        if s:
                            words.append(s)
        return words_to_cells(words, self.name)


class EasyOCREngine(OCREngine):
    """UNTESTED adapter (EasyOCR readtext API)."""
    name = "easyocr"

    def __init__(self):
        self._reader = None
        self._tried = False

    def available(self) -> bool:
        if self._tried:
            return self._reader is not None
        self._tried = True
        try:
            import easyocr
            self._reader = easyocr.Reader(["en", "hi"], gpu=False, verbose=False)
        except Exception as exc:
            logger.info("EasyOCR unavailable: %s", exc)
            self._reader = None
        return self._reader is not None

    def run(self, rgb: np.ndarray) -> List[Span]:
        spans: List[Span] = []
        for box, txt, conf in self._reader.readtext(rgb, detail=1, paragraph=False):
            s = _mk_span(txt, *_poly_to_box(box), float(conf), self.name)
            if s:
                spans.append(s)
        return spans


_ENGINE_CLASSES = {
    "rapidocr": RapidOCREngine, "tesseract": TesseractEngine, "paddleocr": PaddleOCREngine,
    "doctr": DocTREngine, "easyocr": EasyOCREngine,
}
_ENGINE_CACHE: Dict[str, OCREngine] = {}


def get_engine(name: str) -> Optional[OCREngine]:
    if name not in _ENGINE_CLASSES:
        return None
    if name not in _ENGINE_CACHE:
        _ENGINE_CACHE[name] = _ENGINE_CLASSES[name]()
    eng = _ENGINE_CACHE[name]
    try:
        return eng if eng.available() else None
    except Exception as exc:
        logger.info("engine %s not usable: %s", name, exc)
        return None


def installed_engines() -> List[str]:
    return [n for n in _ENGINE_CLASSES if get_engine(n) is not None]


# ----------------------------------------------------------------------------------------------
# numeric clean-up applied to OCR text (only to tokens that clearly are amounts / dates)
# ----------------------------------------------------------------------------------------------
_AMOUNT_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?(?:\s?(?:Cr|Dr|CR|DR))?$|^[+-]?\d+(?:\.\d{1,2})?$")
_DIGITISH = {"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "i": "1",
             "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2", "G": "6"}


def fix_numeric_confusions(text: str) -> str:
    """'1,23,4S6.OO' -> '1,23,456.00'. Applied only if the token is mostly digits AND the corrected token
    is a well-formed amount; otherwise the text is returned unchanged."""
    t = text.strip()
    core = re.sub(r"(?:\s?(?:Cr|Dr|CR|DR))$", "", t)
    if len(core) < 3 or " " in core:
        return text
    digitish = sum(ch.isdigit() or ch in ",." for ch in core)
    if digitish / len(core) < 0.6:
        return text
    fixed = "".join(_DIGITISH.get(ch, ch) for ch in core)
    suffix = t[len(core):]
    # decimal comma mistaken for a thousands separator: '1,23,456,78' -> '1,23,456.78'
    if "." not in fixed and re.fullmatch(r"[+-]?\d{1,3}(?:,\d{2,3})*,\d{2}", fixed):
        head, tail = fixed.rsplit(",", 1)
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{2,3})*", head):
            fixed = f"{head}.{tail}"
    if _AMOUNT_RE.match(fixed + suffix):
        return fixed + suffix
    return text


# ----------------------------------------------------------------------------------------------
# ensemble voting
# ----------------------------------------------------------------------------------------------
def _inter(a: List[float], b: List[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih


def _area(a: List[float]) -> float:
    return max(1.0, (a[2] - a[0]) * (a[3] - a[1]))


def _ext_ratio(a: Span, b: Span) -> float:
    """Overlap relative to the LARGER box: high only when both spans cover the same extent (same segmentation)."""
    return _inter(a["bbox"], b["bbox"]) / max(_area(a["bbox"]), _area(b["bbox"]))


def _ovl_min(a: List[float], b: List[float]) -> float:
    """Overlap relative to the SMALLER box: high when one span sits inside the other."""
    return _inter(a, b) / min(_area(a), _area(b))


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _vote_weight(s: Span, text: str) -> float:
    w = ENGINE_WEIGHT.get(s["engine"], 0.7) * max(0.05, s["conf"])
    if _AMOUNT_RE.match(text):
        w *= 1.25          # well-formed amounts are more likely right than garbled ones
    return w


def _add_vote(votes: Dict[str, Dict[str, Any]], s: Span) -> None:
    txt = fix_numeric_confusions(s["text"])
    key = _norm_key(txt)
    slot = votes.setdefault(key, {"w": 0.0, "n": 0, "text": txt, "best": s, "engines": set()})
    slot["w"] += _vote_weight(s, txt)
    slot["n"] += 1
    slot["engines"].add(s["engine"])
    if len(txt.split()) > len(slot["text"].split()):
        slot["text"] = txt          # same letters, more word breaks: the engine that lost the spaces is the wrong one
    if s["conf"] > slot["best"]["conf"]:
        slot["best"] = s


def _resolve(votes: Dict[str, Dict[str, Any]], present: int) -> Span:
    ranked = sorted(votes.values(), key=lambda v: v["w"], reverse=True)
    top = ranked[0]
    total_w = sum(v["w"] for v in ranked) or 1.0
    out = dict(top["best"])
    out["text"] = top["text"]
    out["conf"] = round(min(1.0, (top["w"] / total_w) * (sum(v["best"]["conf"] for v in ranked) / len(ranked)) ** 0.5), 4)
    out["votes"] = top["n"]
    out["agreement"] = round(min(1.0, top["n"] / max(1, present)), 3)
    out["engines"] = sorted(top["engines"])
    out["alts"] = [v["text"] for v in ranked[1:4]]
    out["engine"] = "+".join(sorted(top["engines"]))
    return out


def merge_runs(runs: List[List[Span]]) -> List[Span]:
    """Merge several (engine x image-variant) runs.

    Engines segment a line differently (one returns the whole line, another its cells), so clustering every
    span with every other span destroys text. Instead:
      1. the run with the most confident text is the PRIMARY segmentation;
      2. each primary span is verified by weighted vote against spans of the same extent in the other runs
         (a longer line that merely CONTAINS the same text counts as support, not as a competing reading);
      3. spans found by other runs where the primary found nothing (missed lines) are added.
    Every result carries 'agreement' (share of runs confirming the text) and 'alts' for disagreement flags."""
    runs = [r for r in runs if r]
    if not runs:
        return []
    if len(runs) == 1:
        out = []
        for s in runs[0]:
            d = dict(s)
            d["text"] = fix_numeric_confusions(s["text"])
            d["votes"], d["agreement"], d["alts"] = 1, 1.0, []
            out.append(d)
        return out

    def score(r: List[Span]):
        return (sum(len(x["text"]) * x["conf"] for x in r), len(r))

    pi = max(range(len(runs)), key=lambda i: score(runs[i]))
    primary, others = runs[pi], [r for i, r in enumerate(runs) if i != pi]
    used = set()
    merged: List[Span] = []

    for p in primary:
        votes: Dict[str, Dict[str, Any]] = {}
        _add_vote(votes, p)
        present = 1
        pkey = _norm_key(fix_numeric_confusions(p["text"]))
        supports = 0
        for ri, r in enumerate(others):
            same = [q for q in r if _ext_ratio(p, q) >= 0.5]
            if same:
                q = max(same, key=lambda sp: _ext_ratio(p, sp))
                _add_vote(votes, q)
                used.add((ri, id(q)))
                present += 1
                continue
            inside = [q for q in r if _ovl_min(p["bbox"], q["bbox"]) >= 0.6 and len(_norm_key(q["text"])) > len(pkey)]
            if inside:
                present += 1
                if pkey and any(pkey in _norm_key(q["text"]) for q in inside):
                    supports += 1
                for q in inside:
                    used.add((ri, id(q)))
        res = _resolve(votes, present)
        if supports and _norm_key(res["text"]) == pkey:
            res["votes"] += supports
            res["agreement"] = round(min(1.0, res["votes"] / max(1, present)), 3)
        merged.append(res)

    # lines the primary run missed entirely
    extras: List[Tuple[int, Span]] = []
    for ri, r in enumerate(others):
        for q in r:
            if (ri, id(q)) in used:
                continue
            if any(_ovl_min(q["bbox"], p["bbox"]) >= 0.3 for p in primary):
                continue
            extras.append((ri, q))
    groups: List[List[Span]] = []
    for ri, q in sorted(extras, key=lambda t: (t[1]["bbox"][1], t[1]["bbox"][0])):
        for g in groups:
            if _ext_ratio(g[0], q) >= 0.5:
                g.append(q)
                break
        else:
            groups.append([q])
    for g in groups:
        votes = {}
        for q in g:
            _add_vote(votes, q)
        merged.append(_resolve(votes, len(runs)))

    merged.sort(key=lambda s: (s["cy"], s["cx"]))
    return merged



# ----------------------------------------------------------------------------------------------
# page-level entry point
# ----------------------------------------------------------------------------------------------
def choose_engines(mode: str) -> List[str]:
    forced = os.environ.get("DOC_OCR_ENGINES", "").strip()
    if forced:
        names = [n.strip().lower() for n in forced.split(",") if n.strip()]
        return [n for n in names if get_engine(n) is not None]
    if mode == "fast":
        for n in ("rapidocr", "tesseract", "paddleocr", "doctr", "easyocr"):
            if get_engine(n):
                return [n]
        return []
    if mode == "accurate":
        for n in ("paddleocr", "doctr", "easyocr"):          # a heavy engine on its own is enough
            if get_engine(n):
                return [n]
        return [n for n in ("rapidocr", "tesseract") if get_engine(n)]   # otherwise the two light ones cross-check
    return installed_engines()          # max


def ocr_page_image(rgb: np.ndarray, mode: str = "max", psm: int = 6) -> Dict[str, Any]:
    """OCR one page image (RGB uint8 array at the render DPI).

    Returns spans in the coordinate frame of the INPUT image (deskew keeps the frame; up-scaling is undone),
    plus a small report. No text ever leaves the process."""
    report: Dict[str, Any] = {"mode": mode, "engines": [], "variants": [], "skew_deg": 0.0, "errors": []}
    cv2 = _cv2()
    work = rgb
    if cv2 is not None and mode != "fast":
        angle = estimate_skew_angle(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if abs(angle) >= 0.3:
            work = rotate_keep_size(rgb, -angle)   # undo the skew
            report["skew_deg"] = round(angle, 2)

    engines = choose_engines(mode)
    report["engines"] = engines
    if not engines:
        report["errors"].append("No OCR engine is installed (pip install rapidocr_onnxruntime).")
        return {"spans": [], "report": report}

    plan = {"fast": [("color", None)], "accurate": [("normalized", None)],
            "max": [("color", None), ("normalized", None)]}.get(mode, [("color", None)])
    runs: List[List[Span]] = []
    for eng_name in engines:
        eng = get_engine(eng_name)
        if eng is None:
            continue
        eng_plan = list(plan)
        if mode == "max" and eng_name == "tesseract":
            eng_plan.append(("binary", None))          # Tesseract likes hard-thresholded input
        if mode == "max" and eng_name != "tesseract":
            eng_plan.append(("color", 1.4))            # second scale: a detector can lose a line at one scale
        for v, force_scale in eng_plan:
            try:
                img_v = make_variant(work, v)
                if force_scale:
                    img_v, scale = scale_by(img_v, force_scale)
                else:
                    img_v, scale = upscale_for_ocr(img_v)
                if isinstance(eng, TesseractEngine):
                    eng.psm = psm
                spans = eng.run(img_v)
                if scale != 1.0:
                    for sp in spans:
                        sp["bbox"] = [round(c / scale, 2) for c in sp["bbox"]]
                        sp["cx"], sp["cy"] = round(sp["cx"] / scale, 2), round(sp["cy"] / scale, 2)
                runs.append(spans)
                report["variants"].append(f"{eng_name}:{v}@{force_scale or round(scale, 2)}:{len(spans)}")
            except Exception as exc:
                report["errors"].append(f"{eng_name}:{v}: {exc}")
                logger.warning("OCR engine %s (%s) failed: %s", eng_name, v, exc)

    runs = [r for r in runs if r]
    if not runs:
        return {"spans": [], "report": report}
    spans = merge_runs(runs)
    report["mean_conf"] = round(sum(s["conf"] for s in spans) / max(1, len(spans)), 4)
    report["mean_agreement"] = round(sum(s.get("agreement", 1.0) for s in spans) / max(1, len(spans)), 4)
    report["low_agreement_spans"] = sum(1 for s in spans if s.get("agreement", 1.0) < 0.6)
    return {"spans": spans, "report": report}
