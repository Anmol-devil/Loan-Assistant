"""Sandbox worker. Runs in a separate, resource-limited, network-less process: `python -I worker.py`.

It is the ONLY place where untrusted bytes meet complex parsers (pypdf, pdfium, Pillow, zipfile, XML regexes).
It reads one JSON request on stdin, prints ONE JSON line of *facts* on stdout, and never decides anything:
the rules that turn facts into findings live in the parent (rules.py). If this process crashes, times out or
runs out of memory, the parent treats that as evidence against the file.

Self-contained on purpose: with `-I` the script directory is not importable, so nothing here imports docparser.
Passwords arrive on stdin only (never argv/env/disk) and are never echoed back.
"""
from __future__ import annotations

import json
import os
import re
import sys
import zlib

WORKER_VERSION = 1
MAX_PART = 20 << 20            # max bytes read from any single container member / text sample


def apply_limits(lim: dict) -> None:
    """Self-imposed resource limits (POSIX). The parent also enforces a wall-clock timeout + memory watchdog."""
    try:
        import resource
        mb = 1 << 20
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if lim.get("rlimit_cpu"):
            resource.setrlimit(resource.RLIMIT_CPU, (lim["rlimit_cpu"], lim["rlimit_cpu"] + 5))
        if lim.get("rlimit_as_mb"):
            resource.setrlimit(resource.RLIMIT_AS, (lim["rlimit_as_mb"] * mb, lim["rlimit_as_mb"] * mb))
        if lim.get("rlimit_fsize_mb"):
            resource.setrlimit(resource.RLIMIT_FSIZE, (lim["rlimit_fsize_mb"] * mb, lim["rlimit_fsize_mb"] * mb))
    except Exception:
        pass


def sniff(path: str) -> str:
    with open(path, "rb") as f:
        h = f.read(2048)
    if b"%PDF-" in h[:1024]:
        return "pdf"
    if h[:3] == b"\xff\xd8\xff" or h[:8] == b"\x89PNG\r\n\x1a\n" or h[:6] in (b"GIF87a", b"GIF89a") \
            or h[:4] in (b"II*\x00", b"MM\x00*") or h[:2] == b"BM" or (h[:4] == b"RIFF" and h[8:12] == b"WEBP"):
        return "image"
    if h.startswith(b"PK\x03\x04") or h.startswith(b"PK\x05\x06"):
        return "zip"
    if h.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "ole"
    return "text"


def compile_patterns(req: dict):
    return [(pid, sev, title, re.compile(rx.encode(), re.I | re.M)) for pid, sev, title, rx in req.get("patterns", [])]


def scan_payload(data: bytes, where: str, pats, hits: list, seen: set) -> None:
    for pid, sev, title, rx in pats:
        if (pid, where) not in seen and rx.search(data):
            seen.add((pid, where))
            hits.append({"id": pid, "severity": sev, "title": title, "where": where})


# ----------------------------------------------------------------------------- PDF
INTERESTING = {"JavaScript", "JS", "Launch", "OpenAction", "AA", "EmbeddedFile", "RichMedia", "XFA", "SubmitForm",
               "GoToR", "GoToE", "ImportData", "URI", "JBIG2Decode", "Movie", "Sound", "Rendition"}
ACTION_NAMES = {"Launch", "JavaScript", "URI", "GoToR", "GoToE", "SubmitForm", "ImportData", "Rendition"}


def _peek_stream(obj, n: int = 16) -> bytes:
    """First n decoded bytes of a stream without decompressing the whole thing (zip-bomb safe)."""
    try:
        raw = obj._data if hasattr(obj, "_data") else obj.get_data()
        filt = str(obj.get("/Filter", ""))
        if "FlateDecode" in filt and isinstance(raw, (bytes, bytearray)):
            return zlib.decompressobj().decompress(bytes(raw), n)
        return bytes(raw[:n])
    except Exception:
        return b""


def inspect_pdf(path: str, req: dict, facts: dict, hits: list, seen: set, pats) -> None:
    from pypdf import PdfReader
    lim = req["limits"]
    out = {"parsed": False, "encrypted": False, "needs_password": False, "decrypted": False}
    facts["pdf"] = out
    reader = PdfReader(path, strict=False)
    if reader.is_encrypted:
        out["encrypted"] = True
        ok = False
        for i, pw in enumerate(req.get("passwords", [])):
            try:
                if int(reader.decrypt(pw)) > 0:          # 1 = user password, 2 = owner password
                    ok = True
                    out["password_index"] = i
                    break
            except Exception:
                continue
        if not ok:
            out["needs_password"] = True
            return
        out["decrypted"] = True
        if req.get("decrypt_to"):
            from pypdf import PdfWriter
            w = PdfWriter(clone_from=reader)
            with open(req["decrypt_to"], "wb") as fh:
                w.write(fh)
            out["decrypted_to"] = req["decrypt_to"]

    out["pages"] = len(reader.pages)
    counts: dict = {}
    embedded, uris, sigs = [], [], []
    size = os.path.getsize(path)

    def bump(k: str) -> None:
        counts[k] = counts.get(k, 0) + 1

    def walk(o, depth=0):
        if depth > 8:
            return
        try:
            o = o.get_object() if hasattr(o, "get_object") else o
        except Exception:
            return
        if isinstance(o, dict):
            for k, v in o.items():
                ks = str(k).lstrip("/")
                if ks in INTERESTING:
                    bump(ks)
                if ks == "JS":                           # JavaScript code: a literal string, or an indirect stream
                    try:
                        code = v.get_object() if hasattr(v, "get_object") else v
                        code = code.get_data() if hasattr(code, "get_data") else str(code).encode("utf-8", "ignore")
                        scan_payload(code[:MAX_PART], "pdf_javascript", pats, hits, seen)
                    except Exception:
                        pass
                if ks == "URI" and isinstance(v, str) and len(uris) < 25:
                    uris.append(v[:200])
                if ks == "S" and str(v).lstrip("/") in ACTION_NAMES:
                    bump(str(v).lstrip("/"))
                if not hasattr(v, "idnum"):             # follow direct values only; indirect objects are visited on their own
                    walk(v, depth + 1)
            if o.get("/ByteRange") is not None and len(sigs) < 8:
                try:
                    br = [int(x) for x in o["/ByteRange"]]
                    sigs.append({"byte_range": br, "covers_whole_file": len(br) == 4 and br[2] + br[3] >= size - 2,
                                 "name": str(o.get("/Name", ""))[:80], "date": str(o.get("/M", ""))[:40],
                                 "sub_filter": str(o.get("/SubFilter", ""))[:40]})
                except Exception:
                    pass
        elif isinstance(o, (list, tuple)):
            for v in o[:2000]:
                if not hasattr(v, "idnum"):
                    walk(v, depth + 1)

    nums = [(n, g) for g, d in getattr(reader, "xref", {}).items() for n in d]
    nums += [(n, 0) for n in getattr(reader, "xref_objStm", {})]
    out["objects"] = len(nums)
    out["objects_truncated"] = len(nums) > lim["max_pdf_objects"]
    from pypdf.generic import IndirectObject
    for num, gen in nums[: lim["max_pdf_objects"]]:
        try:
            obj = reader.get_object(IndirectObject(num, gen, reader))
        except Exception:
            continue
        if obj is None:
            continue
        walk(obj)
        try:
            if isinstance(obj, dict) and str(obj.get("/Type", "")) == "/EmbeddedFile" and len(embedded) < 20:
                embedded.append({"size": int(obj.get("/Length", 0) or 0) if not hasattr(obj.get("/Length"), "idnum") else 0,
                                 "magic_hex": _peek_stream(obj).hex()})
            if isinstance(obj, dict) and str(obj.get("/Type", "")) == "/Filespec":
                nm = str(obj.get("/UF") or obj.get("/F") or "")[:120]
                if nm:
                    embedded.append({"name": nm})
        except Exception:
            pass
    out.update(parsed=True, counts=counts, embedded=embedded, uris=uris, signatures=sigs)

    try:
        sizes = []
        for i in range(min(3, out["pages"])):
            mb = reader.pages[i].mediabox
            sizes.append((float(mb.width), float(mb.height)))
        out["page_size_pt"] = sizes[0] if sizes else None
        out["page_size_max_pt"] = max((max(w, h) for w, h in sizes), default=0)
    except Exception:
        pass

    meta = {}
    try:
        info = reader.metadata or {}
        for k in ("/Title", "/Author", "/Creator", "/Producer", "/CreationDate", "/ModDate", "/Subject", "/Keywords"):
            if info.get(k) is not None:
                meta[k.lstrip("/").lower()] = str(info.get(k))[:200]
        xmp = reader.trailer["/Root"].get("/Metadata")
        if xmp is not None:
            raw = xmp.get_object().get_data()[:MAX_PART]
            for tag, key in ((b"xmp:CreatorTool", "xmp_creator_tool"), (b"pdf:Producer", "xmp_producer"),
                             (b"xmp:ModifyDate", "xmp_modify_date"), (b"xmp:CreateDate", "xmp_create_date"),
                             (b"xmpMM:DocumentID", "xmp_document_id"), (b"xmpMM:InstanceID", "xmp_instance_id")):
                m = re.search(rb"<" + tag + rb"[^>]*>([^<]{1,200})<", raw)
                if m:
                    meta[key] = m.group(1).decode("utf-8", "replace").strip()
            meta["xmp_history_events"] = len(re.findall(rb"stEvt:action", raw))
    except Exception:
        pass
    facts["metadata"] = meta


def render_check_pdf(path: str, facts: dict, req: dict) -> None:
    """Dry-run: can pdfium open the file and rasterise page 1? A crash here is caught by the parent."""
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(path)
        n = len(pdf)
        facts["pdf"]["pdfium_pages"] = n
        if n:
            page = pdf[0]
            w, h = page.get_size()
            scale = min(0.5, 600.0 / max(w, h, 1))
            page.render(scale=scale)
            page.close()
        pdf.close()
        facts["pdf"]["render_ok"] = True
    except Exception as e:                       # pdfium reports bad files as exceptions: that is just "invalid", not a crash
        facts["pdf"]["render_ok"] = False
        facts["pdf"]["render_error"] = f"{type(e).__name__}: {str(e)[:150]}"


# ----------------------------------------------------------------------------- ZIP / OOXML
EXEC_EXT = (".exe", ".dll", ".scr", ".bat", ".cmd", ".com", ".msi", ".js", ".vbs", ".ps1", ".jar", ".hta", ".lnk", ".sh", ".apk")
ARCH_EXT = (".zip", ".rar", ".7z", ".gz", ".tgz", ".tar", ".bz2", ".xz", ".cab", ".iso")


def _magic_kind(h: bytes) -> str:
    if h[:2] == b"MZ":
        return "pe"
    if h[:4] == b"\x7fELF":
        return "elf"
    if h[:4] in (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
        return "macho"
    if h[:2] == b"#!":
        return "script"
    if h[:4] == b"PK\x03\x04":
        return "zip"
    if h[:4] == b"Rar!" or h[:4] == b"7z\xbc\xaf":
        return "archive"
    return ""


def inspect_zip(path: str, req: dict, facts: dict, hits: list, seen: set, pats) -> None:
    import zipfile
    lim = req["limits"]
    out = {"parsed": False}
    facts["zip"] = out
    zf = zipfile.ZipFile(path)                        # reads the central directory only
    infos = zf.infolist()
    out["entries"] = len(infos)
    if len(infos) > lim["max_zip_entries"] * 20:
        out["parsed"] = True
        out["too_many_entries"] = True
        return
    total_u = sum(i.file_size for i in infos)
    total_c = sum(i.compress_size for i in infos)
    out.update(total_uncompressed=total_u, total_compressed=total_c,
               ratio=round(total_u / max(total_c, 1), 1),
               max_entry_ratio=round(max((i.file_size / max(i.compress_size, 1) for i in infos if i.file_size > (10 << 20)), default=0), 1))
    names = [i.filename for i in infos]
    out["traversal"] = [n for n in names if n.startswith(("/", "\\")) or ".." in re.split(r"[\\/]", n) or re.match(r"^[A-Za-z]:", n)][:10]
    out["encrypted_entries"] = sum(1 for i in infos if i.flag_bits & 0x1)
    out["nested_archives"] = [n for n in names if n.lower().endswith(ARCH_EXT)][:10]
    out["exec_members"] = [n for n in names if n.lower().endswith(EXEC_EXT)][:10]
    # overlapping local-header/data regions (the 2019 "overlap" zip bomb): lower-bound end of each entry vs next start
    by_off = sorted(infos, key=lambda i: i.header_offset)
    out["overlap"] = any(a.header_offset + 30 + len(a.filename.encode()) + a.compress_size > b.header_offset
                         for a, b in zip(by_off, by_off[1:]))

    magic_hits = []
    for i in infos[:3000]:
        if i.is_dir() or i.flag_bits & 0x1 or i.file_size == 0:
            continue
        try:
            with zf.open(i) as fh:
                k = _magic_kind(fh.read(4))
            if k:
                magic_hits.append({"name": i.filename[:100], "kind": k})
        except Exception:
            continue
    out["magic_members"] = magic_hits[:10]

    lower = {n.lower(): n for n in names}
    ct = "[content_types].xml" in lower
    main = next((p for p in ("word/document.xml", "xl/workbook.xml", "ppt/presentation.xml") if p in lower), "")
    out.update(is_ooxml=ct and bool(main), main_part=main)
    out["vba"] = any(n.endswith("vbaproject.bin") for n in lower)
    out["activex"] = sum(1 for n in lower if n.startswith(("word/activex/", "xl/activex/", "ppt/activex/")))
    out["embeddings"] = [n for n in names if re.match(r"^(word|xl|ppt)/embeddings/", n, re.I)][:10]

    ext_rels, dtd, dde = [], [], False
    for name in names:
        ln = name.lower()
        if not (ln.endswith(".rels") or ln in ("word/document.xml", "xl/workbook.xml", "ppt/presentation.xml")
                or ln.startswith(("word/", "xl/worksheets/", "ppt/slides/")) and ln.endswith(".xml")):
            continue
        try:
            with zf.open(name) as fh:
                data = fh.read(MAX_PART + 1)
        except Exception:
            continue
        if len(data) > MAX_PART:
            out.setdefault("oversize_parts", []).append(name[:100])
            data = data[:MAX_PART]
        if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
            dtd.append(name[:100])
        if ln.endswith(".rels"):
            for m in re.finditer(rb"<Relationship\b[^>]*>", data):
                tag = m.group(0)
                if b'TargetMode="External"' in tag:
                    t = re.search(rb'Type="[^"]*/([A-Za-z]+)"', tag)
                    tg = re.search(rb'Target="([^"]{0,300})"', tag)
                    ext_rels.append({"type": (t.group(1).decode() if t else "?"), "target": (tg.group(1).decode("utf-8", "replace") if tg else "")})
        else:
            if re.search(rb"DDEAUTO|\bDDE\s", data):
                dde = True
            scan_payload(data, name, pats, hits, seen)
    out.update(external_rels=ext_rels[:30], dtd=dtd[:5], dde=dde, parsed=True)

    meta = {}
    for part, pairs in (("docprops/core.xml", (("dc:creator", "creator"), ("cp:lastModifiedBy", "last_modified_by"),
                                               ("dcterms:created", "created"), ("dcterms:modified", "modified"),
                                               ("cp:revision", "revision"), ("dc:title", "title"))),
                        ("docprops/app.xml", (("Application", "application"), ("AppVersion", "app_version"),
                                              ("Company", "company"), ("TotalTime", "total_time")))):
        if part in lower:
            try:
                with zf.open(lower[part]) as fh:
                    data = fh.read(200_000)
                for tag, key in pairs:
                    m = re.search(rb"<" + tag.encode() + rb"[^>]*>([^<]{1,200})<", data)
                    if m:
                        meta[key] = m.group(1).decode("utf-8", "replace").strip()
            except Exception:
                pass
    facts["metadata"] = meta
    zf.close()


def decrypt_ooxml(path: str, req: dict, facts: dict) -> bool:
    """Office 'password to open' files are OLE wrappers (EncryptedPackage). Needs the optional msoffcrypto-tool."""
    out = facts.setdefault("ole", {})
    try:
        import msoffcrypto
    except ImportError:
        out["decrypt_unavailable"] = "msoffcrypto-tool is not installed"
        return False
    with open(path, "rb") as fh:
        office = msoffcrypto.OfficeFile(fh)
        if not office.is_encrypted():
            return False
        out["encrypted"] = True
        for i, pw in enumerate(req.get("passwords", [])):
            try:
                office.load_key(password=pw)
                if req.get("decrypt_to"):
                    with open(req["decrypt_to"], "wb") as o:
                        office.decrypt(o)
                    out.update(decrypted=True, password_index=i, decrypted_to=req["decrypt_to"])
                    return True
            except Exception:
                continue
    out["needs_password"] = True
    return False


# ----------------------------------------------------------------------------- images
def inspect_image(path: str, req: dict, facts: dict) -> None:
    from PIL import Image
    lim = req["limits"]
    Image.MAX_IMAGE_PIXELS = None                      # we enforce our own limit below
    out = {"decoded": False}
    facts["image"] = out
    allowed = ["JPEG", "PNG", "TIFF", "BMP", "WEBP", "GIF"]   # no EPS/PS: Pillow would call Ghostscript
    try:
        im = Image.open(path, formats=allowed)
    except Exception as e:
        out["open_error"] = f"{type(e).__name__}: {str(e)[:150]}"
        return
    w, h = im.size
    out.update(format=im.format, width=w, height=h, megapixels=round(w * h / 1e6, 2), mode=im.mode,
               frames=int(getattr(im, "n_frames", 1) or 1))
    meta = {}
    try:
        ex = im.getexif()
        tags = {271: "make", 272: "model", 305: "software", 306: "datetime", 315: "artist", 33432: "copyright", 270: "description"}
        for t, k in tags.items():
            if ex.get(t):
                meta[k] = str(ex.get(t))[:150]
        try:
            ifd = ex.get_ifd(0x8769)
            if ifd.get(36867):
                meta["datetime_original"] = str(ifd[36867])
            if ifd.get(0xA431) or ifd.get(0xA434):
                meta["lens_or_serial"] = True
        except Exception:
            pass
        try:
            if ex.get_ifd(0x8825):
                meta["gps_present"] = True
        except Exception:
            pass
        for k in ("Software", "Comment", "Description", "Creation Time", "Author"):
            v = im.info.get(k)
            if isinstance(v, (str, bytes)) and v:
                meta[("png_" + k.lower().replace(" ", "_"))] = (v.decode("utf-8", "replace") if isinstance(v, bytes) else v)[:150]
        if "icc_profile" in im.info:
            meta["icc_profile"] = True
    except Exception:
        pass
    facts["metadata"] = meta
    if out["megapixels"] <= lim["max_image_megapixels"] and out["frames"] <= lim["max_image_frames"]:
        try:
            im.load()                                  # full decode of frame 1 inside the sandbox
            out["decoded"] = True
        except Exception as e:
            out["decode_error"] = f"{type(e).__name__}: {str(e)[:150]}"


def inspect_text(path: str, req: dict, facts: dict, hits: list, seen: set, pats) -> None:
    with open(path, "rb") as f:
        data = f.read(MAX_PART)
    facts["text"] = {"bytes_read": len(data), "nul_ratio": round(data.count(b"\x00") / max(len(data), 1), 4)}
    scan_payload(data, "text", pats, hits, seen)


# ----------------------------------------------------------------------------- main
def main() -> int:
    req = json.loads(sys.stdin.read())
    apply_limits(req["limits"])
    path = req["path"]
    kind = sniff(path)
    facts: dict = {"worker_version": WORKER_VERSION, "kind": kind, "errors": [], "payload_hits": [], "metadata": {}}
    hits, seen, pats = facts["payload_hits"], set(), compile_patterns(req)

    def guarded(label, fn, *a):
        try:
            fn(*a)
        except MemoryError:
            facts["errors"].append(f"{label}: MemoryError")
            facts["memory_error"] = True
        except Exception as e:
            facts["errors"].append(f"{label}: {type(e).__name__}: {str(e)[:200]}")

    if kind == "pdf":
        guarded("pdf", inspect_pdf, path, req, facts, hits, seen, pats)
        pdf = facts.get("pdf") or {}
        if not pdf.get("encrypted"):                   # encrypted files are rendered on the re-scan of the decrypted copy
            facts.setdefault("pdf", {})
            guarded("render", render_check_pdf, path, facts, req)
    elif kind == "zip":
        guarded("zip", inspect_zip, path, req, facts, hits, seen, pats)
    elif kind == "image":
        guarded("image", inspect_image, path, req, facts)
    elif kind == "ole":
        guarded("ole", decrypt_ooxml, path, req, facts)
    else:
        guarded("text", inspect_text, path, req, facts, hits, seen, pats)

    sys.stdout.write(json.dumps(facts, default=str))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
