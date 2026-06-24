import re

PDF_PATH = "/home/hugo/kontenery/backend/data/Instrukcje PDF/FOPS_latex3200.pdf"
COLLECTION_NAME = "latex_3200_v2_PL"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "/home/hugo/kontenery/backend/models/paraphrase-multilingual-MiniLM-L12-v2"
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
MIN_IMAGE_SIZE = 50   # px – filtruj mikroikonki; tabelki ostrzeżeń BHP zostawiamy
MACHINE_NAME = "Latex 3200"
SOURCE_FILE = "FOPS_latex3200.pdf"
DOC_TITLE = "FOPS Latex 3200 – Instrukcja serwisowa"
LANGUAGE = "pl"

_re_odd  = re.compile(r"PLWW\s+(?:.+\s)?(\d+)\s*$")  # nieparzyste: "PLWW Środki ostrożności 3" lub "PLWW 431"
_re_even = re.compile(r"^\s*(\d+)\s+.+PLWW")   # parzyste:    "2 Rozdział 1  Wstęp PLWW"

def extract_page_number(footer_text):
    m = _re_odd.search(footer_text) or _re_even.match(footer_text)
    return int(m.group(1)) if m else None


def extract_caption(page, img_bbox, raw_blocks):
    # Znajdź blok tekstowy najbliżej nad obrazem (max 150px odstępu)
    img_top = img_bbox[1]
    best_text = None
    best_dist = float("inf")
    for block in raw_blocks:
        if block["type"] != 0:
            continue
        block_bottom = block["bbox"][3]
        if block_bottom <= img_top:
            dist = img_top - block_bottom
            if dist < best_dist and dist <= 150:
                best_dist = dist
                best_text = " ".join(
                    span["text"]
                    for line in block["lines"]
                    for span in line["spans"]
                ).strip()
    return best_text or None
