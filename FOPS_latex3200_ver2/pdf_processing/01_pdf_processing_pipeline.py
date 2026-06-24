"""
Orkiestracja pipeline'u indeksowania PDF → Qdrant.
Zastępuje 05_main.py.

Użycie:
    python3 -m pdf_processing.pdf_processing_pipeline                    # domyślnie configs.latex3200
    python3 -m pdf_processing.pdf_processing_pipeline configs.latex3200  # jawny config
    python3 -m pdf_processing.pdf_processing_pipeline configs.epson      # przyszłe maszyny
"""
import sys
import importlib
from qdrant_client.http.models import PointStruct

from .extractor import get_toc, extract_pages
from .structure import build_toc_index, get_section_for_page, split_all_blocks_by_toc
from .chunker   import chunk_blocks
from .embedder  import embed_texts, build_sparse_vector, prepare_image_embedding_text
from .indexer   import upload_to_qdrant


def main(cfg):
    print(f"Config:     {cfg.__name__}")
    print(f"Extracting: {cfg.PDF_PATH}")

    toc = get_toc(cfg.PDF_PATH)
    print(f"TOC entries: {len(toc)}")
    sections = build_toc_index(toc)

    pages = extract_pages(cfg.PDF_PATH, cfg)
    print(f"Pages extracted: {len(pages)}")

    all_points = []
    point_id   = 0

    # --- tekst (chunki mogą przekraczać granice stron) ---
    all_blocks   = [b for page in pages for b in page["text_blocks"]]
    block_groups = split_all_blocks_by_toc(all_blocks, sections)

    for section_meta, group_blocks in block_groups:
        if not any(b["text"].strip() for b in group_blocks):
            continue
        chunks  = chunk_blocks(group_blocks, cfg.CHUNK_SIZE)
        vectors = embed_texts([text for text, _ in chunks], cfg.EMBEDDING_MODEL)

        for (chunk, page_num), vector in zip(chunks, vectors):
            first_line = chunk.split("\n")[0].strip()
            all_points.append(PointStruct(
                id=point_id,
                vector={
                    "dense":  vector.tolist(),
                    "sparse": build_sparse_vector(chunk, boost_text=first_line),
                },
                payload={
                    "language":         cfg.LANGUAGE,
                    "doc_title":        cfg.DOC_TITLE,
                    "source_file":      cfg.SOURCE_FILE,
                    "machine_name":     cfg.MACHINE_NAME,
                    "page":             page_num,
                    "chapter_num":      section_meta["chapter_num"],
                    "chapter_title":    section_meta["chapter_title"],
                    "section_title":    section_meta["section_title"],
                    "subsection_title": section_meta["subsection_title"],
                    "type":             "text",
                    "content":          chunk,
                    "image_caption":    None,
                    "image_width":      None,
                    "image_height":     None,
                    "image_base64":     None,
                },
            ))
            point_id += 1

    # --- obrazy (per strona) ---
    for page in pages:
        page_num = page["page_num"]
        img_meta = get_section_for_page(sections, page["pdf_page_idx"])
        for img in page["images"]:
            embed_text = prepare_image_embedding_text(img)
            vector     = embed_texts([embed_text], cfg.EMBEDDING_MODEL)[0]
            sparse_text = img.get("caption") or "obraz techniczny"
            all_points.append(PointStruct(
                id=point_id,
                vector={
                    "dense":  vector.tolist(),
                    "sparse": build_sparse_vector(sparse_text),
                },
                payload={
                    "language":         cfg.LANGUAGE,
                    "doc_title":        cfg.DOC_TITLE,
                    "source_file":      cfg.SOURCE_FILE,
                    "machine_name":     cfg.MACHINE_NAME,
                    "page":             page_num,
                    "chapter_num":      img_meta["chapter_num"],
                    "chapter_title":    img_meta["chapter_title"],
                    "section_title":    img_meta["section_title"],
                    "subsection_title": img_meta["subsection_title"],
                    "type":             "image",
                    "content":          None,
                    "image_caption":    img.get("caption"),
                    "image_width":      img["width"],
                    "image_height":     img["height"],
                    "image_base64":     img["base64"],
                },
            ))
            point_id += 1

    print(f"Total points: {point_id} (uploading to '{cfg.COLLECTION_NAME}'...)")
    upload_to_qdrant(all_points, cfg)
    print("Done.")


if __name__ == "__main__":
    cfg_name = sys.argv[1] if len(sys.argv) > 1 else "configs.latex3200"
    cfg = importlib.import_module(cfg_name)
    main(cfg)
