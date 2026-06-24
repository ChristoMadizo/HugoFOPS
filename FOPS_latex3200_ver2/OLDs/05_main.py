import sys
from qdrant_client.http.models import PointStruct
import importlib as _il
_cfg = _il.import_module("01_config")
globals().update({k: v for k, v in vars(_cfg).items() if not k.startswith("_")})
_pe = _il.import_module("02_pdf_extractor")
extract_pages, get_toc = _pe.extract_pages, _pe.get_toc
_ps = _il.import_module("03_parser_structure")
build_toc_index, get_section_for_page, split_all_blocks_by_toc = _ps.build_toc_index, _ps.get_section_for_page, _ps.split_all_blocks_by_toc
_ut = _il.import_module("04_utils")
chunk_blocks, embed_texts, prepare_image_embedding_text, upload_to_qdrant, build_sparse_vector = _ut.chunk_blocks, _ut.embed_texts, _ut.prepare_image_embedding_text, _ut.upload_to_qdrant, _ut.build_sparse_vector


def main():
    print(f"Extracting: {PDF_PATH}")
    toc = get_toc(PDF_PATH)
    print(f"TOC entries: {len(toc)}")
    sections = build_toc_index(toc)

    pages = extract_pages(PDF_PATH, min_image_size=MIN_IMAGE_SIZE)
    print(f"Pages extracted: {len(pages)}")

    all_points = []
    point_id = 0

    # --- tekst (chunki przekraczają granice stron) ---
    all_blocks = [b for page in pages for b in page["text_blocks"]]
    block_groups = split_all_blocks_by_toc(all_blocks, sections)

    for section_meta, group_blocks in block_groups:
        if not any(b["text"].strip() for b in group_blocks):
            continue
        chunks = chunk_blocks(group_blocks)
        vectors = embed_texts([text for text, _ in chunks])

        for (chunk, page_num), vector in zip(chunks, vectors):
            payload = {
                "language":          LANGUAGE,
                "doc_title":         DOC_TITLE,
                "source_file":       SOURCE_FILE,
                "machine_name":      MACHINE_NAME,
                "page":              page_num,
                "chapter_num":       section_meta["chapter_num"],
                "chapter_title":     section_meta["chapter_title"],
                "section_title":     section_meta["section_title"],
                "subsection_title":  section_meta["subsection_title"],
                "type":              "text",
                "content":           chunk,
                "image_caption":     None,
                "image_width":       None,
                "image_height":      None,
                "image_base64":      None,
            }
            first_line = chunk.split('\n')[0].strip()
            all_points.append(PointStruct(
                id=point_id,
                vector={"dense": vector.tolist(), "sparse": build_sparse_vector(chunk, boost_text=first_line)},
                payload=payload,
            ))
            point_id += 1

    # --- obrazy (per strona) ---
    for page in pages:
        page_num = page["page_num"]
        img_meta = get_section_for_page(sections, page["pdf_page_idx"])
        for img in page["images"]:
            embed_text = prepare_image_embedding_text(img)
            vector = embed_texts([embed_text])[0]
            payload = {
                "language":          LANGUAGE,
                "doc_title":         DOC_TITLE,
                "source_file":       SOURCE_FILE,
                "machine_name":      MACHINE_NAME,
                "page":              page_num,
                "chapter_num":       img_meta["chapter_num"],
                "chapter_title":     img_meta["chapter_title"],
                "section_title":     img_meta["section_title"],
                "subsection_title":  img_meta["subsection_title"],
                "type":              "image",
                "content":           None,
                "image_caption":     img.get("caption"),
                "image_width":       img["width"],
                "image_height":      img["height"],
                "image_base64":      img["base64"],
            }
            sparse_text = img.get("caption") or "obraz techniczny"
            all_points.append(PointStruct(
                id=point_id,
                vector={"dense": vector.tolist(), "sparse": build_sparse_vector(sparse_text)},
                payload=payload,
            ))
            point_id += 1

    print(f"Total points: {point_id} (uploading to '{COLLECTION_NAME}'...)")
    upload_to_qdrant(all_points)
    print("Done.")


if __name__ == "__main__":
    main()
