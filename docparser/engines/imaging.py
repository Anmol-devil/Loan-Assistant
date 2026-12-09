"""Image helpers shared by the OCR engines: render PDF pages, iterate frames, normalise, encode."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Iterator, List, Tuple


def render_pdf_pages(pdf_path: Path, pages_1based: List[int], target_width: float) -> Iterator[Tuple[int, "object"]]:
    """Yield (page_number, PIL image). pdfium is not thread-safe: always call from one thread."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for pn in pages_1based:
            page = pdf[pn - 1]
            try:
                w, _ = page.get_size()
                scale = min(max(target_width / max(w, 1.0), 0.5), 5.0)
                img = page.render(scale=scale).to_pil()
            finally:
                page.close()
            yield pn, img
    finally:
        pdf.close()


def iter_image_frames(path: Path) -> Iterator[Tuple[int, "object"]]:
    from PIL import Image, ImageSequence
    with Image.open(path) as im:
        for i, frame in enumerate(ImageSequence.Iterator(im), start=1):
            yield i, frame.copy()


def load_image_frame(path: Path, page: int):
    """Return frame `page` (1-based) of an image file as a PIL image."""
    from PIL import Image, ImageSequence
    with Image.open(path) as im:
        for i, frame in enumerate(ImageSequence.Iterator(im), start=1):
            if i == page:
                return frame.copy()
    raise IndexError(f"{path.name} has no frame {page}")


def to_rgb(img):
    """EXIF-rotate and flatten transparency onto white; always returns an RGB image."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img if img.mode == "RGB" else img.convert("RGB")


def limit_width(img, max_width: int):
    from PIL import Image
    w, h = img.size
    if w > max_width:
        img = img.resize((max_width, max(1, int(h * max_width / w))), Image.Resampling.LANCZOS)
    return img


def limit_longest_side(img, max_side: int):
    from PIL import Image
    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        k = max_side / longest
        img = img.resize((max(1, int(w * k)), max(1, int(h * k))), Image.Resampling.LANCZOS)
    return img


def prepare_for_glm(img, max_width: int):
    return limit_width(to_rgb(img), max_width)


def is_blank(img) -> bool:
    """True when the image has essentially no dark pixels."""
    hist = img.convert("L").histogram()
    total = sum(hist) or 1
    return sum(hist[:160]) / total < 0.0005


def encode_jpeg(img, quality: int) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
