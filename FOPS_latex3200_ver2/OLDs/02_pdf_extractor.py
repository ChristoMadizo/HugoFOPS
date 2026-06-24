import fitz
import base64
import re
import importlib as _il
_cfg = _il.import_module("01_config")
extract_page_number = _cfg.extract_page_number
extract_caption     = _cfg.extract_caption


def get_toc(pdf_path):
    doc = fitz.open(pdf_path)
    toc = doc.get_toc()
    if not toc:
        toc = detect_headings_from_fonts(doc)
    doc.close()
    return toc


def detect_headings_from_fonts(doc):
    font_sizes = {}
    for page in doc:
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    size = round(span["size"])
                    text = span["text"].strip()
                    if len(text) > 3:
                        font_sizes.setdefault(size, []).append((page.number + 1, text))

    sorted_sizes = sorted(font_sizes.keys(), reverse=True)
    toc = []
    level_map = {}
    level = 1
    for size in sorted_sizes[:3]:
        level_map[size] = level
        level += 1

    for page in doc:
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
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



def detect_doc_page_number(raw_blocks, page_height, extract_page_number):
    """
    Szuka numeru strony w stopce dokumentu.
    extract_page_number(footer_text) -> int | None  definiowane w config.py.
    Zwraca (page_num, footer_block) lub (None, None).
    """
    footer_y = page_height * 0.88

    footer_blocks = [
        b for b in raw_blocks
        if b["type"] == 0 and b["bbox"][1] >= footer_y
    ]

    if not footer_blocks:
        return None, None

    bottom = max(footer_blocks, key=lambda b: b["bbox"][1])
    text = " ".join(
        span["text"]
        for line in bottom["lines"]
        for span in line["spans"]
    ).strip()

    page_num = extract_page_number(text)
    return page_num, (bottom if page_num is not None else None)


def extract_pages(pdf_path, min_image_size=50):
    doc = fitz.open(pdf_path)
    pages = []

    for page in doc:
        pdf_page_idx = page.number + 1
        raw_blocks = page.get_text("dict")["blocks"]
        page_height = page.rect.height
        doc_page_num, footer_block = detect_doc_page_number(raw_blocks, page_height, extract_page_number)
        page_num = doc_page_num if doc_page_num is not None else pdf_page_idx

        # tekst
        text_blocks = []
        for block in raw_blocks:
            if block is footer_block:
                continue
            if block["type"] != 0:
                continue
            lines_text = []
            font_sizes = []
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
                    "text": text,
                    "bbox": block["bbox"],
                    "font_size": round(avg_font, 1),
                    "page_num": page_num,
                    "pdf_page_idx": pdf_page_idx,
                })

        # obrazy
        images = []
        for img in page.get_images(full=True):
            xref = img[0]
            try:
                pix = fitz.Pixmap(doc, xref)
                if pix.width < min_image_size or pix.height < min_image_size:
                    pix = None
                    continue
                if pix.n > 4:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                png_bytes = pix.tobytes("png")
                b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode()

                # bbox obrazu na stronie
                img_rects = page.get_image_rects(xref)
                bbox = img_rects[0] if img_rects else (0, 0, pix.width, pix.height)

                caption = extract_caption(page, bbox, raw_blocks)

                images.append({
                    "base64": b64,
                    "caption": caption,
                    "bbox": tuple(bbox),
                    "width": pix.width,
                    "height": pix.height
                })
                pix = None
            except Exception:
                continue

        pages.append({
            "page_num":     page_num,
            "pdf_page_idx": pdf_page_idx,
            "text_blocks":  text_blocks,
            "images":       images
        })

    doc.close()
    return pages


