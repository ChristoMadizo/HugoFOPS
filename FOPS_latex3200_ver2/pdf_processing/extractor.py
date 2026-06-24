"""
Ekstrakcja tekstu i obrazów z PDF przy użyciu PyMuPDF.
Zastępuje 02_pdf_extractor.py + logikę extract_page_number/extract_caption z 01_config.py.
"""
import re
import base64
import fitz


def extract_page_number(footer_text, pattern_odd, pattern_even):
    """Wydobywa numer drukowany strony ze stopki. Wzorce specyficzne per PDF (z config)."""
    m = re.search(pattern_odd, footer_text) or re.match(pattern_even, footer_text)
    return int(m.group(1)) if m else None


def extract_caption(page, img_bbox, raw_blocks, max_distance=150):
    """Zwraca tekst bloku najbliżej nad obrazem (max_distance px). None jeśli brak."""
    img_top = img_bbox[1]
    best_text, best_dist = None, float("inf")
    for block in raw_blocks:
        if block["type"] != 0:
            continue
        block_bottom = block["bbox"][3]
        if block_bottom <= img_top:
            dist = img_top - block_bottom
            if dist < best_dist and dist <= max_distance:
                best_dist = dist
                best_text = " ".join(
                    span["text"]
                    for line in block["lines"]
                    for span in line["spans"]
                ).strip()
    return best_text or None


def _detect_doc_page_number(raw_blocks, page_height, pattern_odd, pattern_even):
    footer_y = page_height * 0.88
    footer_blocks = [b for b in raw_blocks if b["type"] == 0 and b["bbox"][1] >= footer_y]
    if not footer_blocks:
        return None, None
    bottom = max(footer_blocks, key=lambda b: b["bbox"][1])
    text = " ".join(
        span["text"] for line in bottom["lines"] for span in line["spans"]
    ).strip()
    page_num = extract_page_number(text, pattern_odd, pattern_even)
    return page_num, (bottom if page_num is not None else None)


def detect_headings_from_fonts(doc):
    """Fallback gdy PDF nie ma zakładek TOC – nagłówki wykrywane po rozmiarze czcionki."""
    font_sizes = {}
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    size = round(span["size"])
                    text = span["text"].strip()
                    if len(text) > 3:
                        font_sizes.setdefault(size, []).append((page.number + 1, text))

    sorted_sizes = sorted(font_sizes.keys(), reverse=True)
    level_map = {size: lvl for lvl, size in enumerate(sorted_sizes[:3], 1)}
    toc = []
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    size = round(span["size"])
                    if size in level_map:
                        text = span["text"].strip()
                        if len(text) > 3:
                            toc.append([level_map[size], text, page.number + 1])
    return toc


def get_toc(pdf_path):
    doc = fitz.open(pdf_path)
    toc = doc.get_toc()
    if not toc:
        toc = detect_headings_from_fonts(doc)
    doc.close()
    return toc


def extract_pages(pdf_path, cfg):
    """
    Ekstrahuje wszystkie strony PDF.
    cfg musi mieć: MIN_IMAGE_SIZE, FOOTER_PATTERN_ODD, FOOTER_PATTERN_EVEN, CAPTION_MAX_DISTANCE.
    Zwraca listę słowników: {page_num, pdf_page_idx, text_blocks, images}.
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page in doc:
        pdf_page_idx = page.number + 1
        raw_blocks = page.get_text("dict")["blocks"]
        page_height = page.rect.height

        doc_page_num, footer_block = _detect_doc_page_number(
            raw_blocks, page_height,
            cfg.FOOTER_PATTERN_ODD, cfg.FOOTER_PATTERN_EVEN,
        )
        page_num = doc_page_num if doc_page_num is not None else pdf_page_idx

        # tekst
        text_blocks = []
        for block in raw_blocks:
            if block is footer_block or block["type"] != 0:
                continue
            lines_text, font_sizes = [], []
            for line in block["lines"]:
                line_text = ""
                for span in line["spans"]:
                    line_text += span["text"]
                    font_sizes.append(span["size"])
                lines_text.append(line_text)
            text = "\n".join(lines_text).strip()
            if text:
                avg_font = sum(font_sizes) / len(font_sizes) if font_sizes else 0
                text_blocks.append({
                    "text":         text,
                    "bbox":         block["bbox"],
                    "font_size":    round(avg_font, 1),
                    "page_num":     page_num,
                    "pdf_page_idx": pdf_page_idx,
                })

        # obrazy
        images = []
        for img in page.get_images(full=True):
            xref = img[0]
            try:
                pix = fitz.Pixmap(doc, xref)
                if pix.width < cfg.MIN_IMAGE_SIZE or pix.height < cfg.MIN_IMAGE_SIZE:
                    continue
                if pix.n > 4:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                png_bytes = pix.tobytes("png")
                b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode()
                img_rects = page.get_image_rects(xref)
                bbox = img_rects[0] if img_rects else (0, 0, pix.width, pix.height)
                caption = extract_caption(page, bbox, raw_blocks, cfg.CAPTION_MAX_DISTANCE)
                images.append({
                    "base64":  b64,
                    "caption": caption,
                    "bbox":    tuple(bbox),
                    "width":   pix.width,
                    "height":  pix.height,
                })
            except Exception:
                continue

        pages.append({
            "page_num":     page_num,
            "pdf_page_idx": pdf_page_idx,
            "text_blocks":  text_blocks,
            "images":       images,
        })

    doc.close()
    return pages
