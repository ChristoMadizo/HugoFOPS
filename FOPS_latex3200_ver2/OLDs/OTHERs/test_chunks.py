"""
Diagnostyka chunk_blocks na wybranym zakresie stron dokumentu.
Użycie:
    python test_chunks.py 43 47          ← podgląd chunków
    python test_chunks.py 45             ← tylko strona 45
    python test_chunks.py 45 --meta      ← pełne metadane jak w Qdrant
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from config import PDF_PATH, MIN_IMAGE_SIZE, CHUNK_SIZE, MACHINE_NAME, SOURCE_FILE, DOC_TITLE, LANGUAGE
from pdf_extractor import extract_pages, get_toc
from parser_structure import build_toc_index, get_section_for_page, split_all_blocks_by_toc
from utils import chunk_blocks, prepare_image_embedding_text

SEP  = "─" * 70
SEP2 = "═" * 70


def test_range(page_from, page_to, show_meta=False):
    print(f"PDF: {PDF_PATH}")
    print(f"CHUNK_SIZE = {CHUNK_SIZE}")
    print(f"Ładowanie stron dokumentu {page_from}–{page_to}...\n")

    toc = get_toc(PDF_PATH)
    sections = build_toc_index(toc)
    all_pages = extract_pages(PDF_PATH, min_image_size=MIN_IMAGE_SIZE)

    # --- tekst ---
    all_blocks = [b for page in all_pages for b in page["text_blocks"]]
    block_groups = split_all_blocks_by_toc(all_blocks, sections)

    point_id = 0
    for section_meta, group_blocks in block_groups:
        if not any(b["text"].strip() for b in group_blocks):
            chunks = chunk_blocks(group_blocks)
            point_id += len(chunks)
            continue

        chunks = chunk_blocks(group_blocks)

        # pokaż grupę jeśli jakikolwiek chunk zaczyna się na stronie z zakresu
        group_chunk_pages = [pg for _, pg in chunks]
        if not any(pg is not None and page_from <= pg <= page_to for pg in group_chunk_pages):
            point_id += len(chunks)
            continue

        first_page = group_blocks[0].get("page_num")
        last_page  = group_blocks[-1].get("page_num")
        page_label = str(first_page) if first_page == last_page else f"{first_page}–{last_page}"

        print(SEP2)
        print(f"STRONY {page_label}  |  bloków: {len(group_blocks)}  |  chunków: {len(chunks)}")
        print(f"  chapter: [{section_meta['chapter_num']}] {section_meta['chapter_title']}")
        if section_meta["section_title"]:
            print(f"  section: {section_meta['section_title']}")
        if section_meta["subsection_title"]:
            print(f"  subsection: {section_meta['subsection_title']}")
        print(SEP2)

        for ch, chunk_page in chunks:
            if show_meta:
                payload = {
                    "language":         LANGUAGE,
                    "doc_title":        DOC_TITLE,
                    "source_file":      SOURCE_FILE,
                    "machine_name":     MACHINE_NAME,
                    "page":             chunk_page,
                    "chapter_num":      section_meta["chapter_num"],
                    "chapter_title":    section_meta["chapter_title"],
                    "section_title":    section_meta["section_title"],
                    "subsection_title": section_meta["subsection_title"],
                    "type":             "text",
                    "content":          ch,
                }
                print(f"  ── PUNKT #{point_id} (text) ──────────────────────────────────────")
                for k, v in payload.items():
                    if k == "content":
                        lines = v.splitlines()
                        print(f"    content ({len(v)} zn):")
                        for ln in lines:
                            print(f"      {ln}")
                    else:
                        print(f"    {k}: {v!r}")
                print()
            else:
                lines = ch.splitlines()
                preview = lines[0][:80] + ("…" if len(lines[0]) > 80 else "")
                sec_label = f"[{section_meta['section_title'] or '-'} / {section_meta['subsection_title'] or '-'}]"
                print(f"  #{point_id} {len(ch):>5} zn  p.{chunk_page}  {sec_label}")
                print(f"         {preview}")
                if len(lines) > 1:
                    if len(ch) <= 400:
                        for ln in lines[1:]:
                            print(f"         {ln}")
                    else:
                        for ln in lines[1:3]:
                            print(f"         {ln}")
                        if len(lines) > 4:
                            print(f"         … ({len(lines)-4} więcej linii) …")
                        print(f"         {lines[-1]}")
                print()
            point_id += 1

    # --- obrazy ---
    for page in all_pages:
        pnum = page["page_num"]
        if pnum < page_from or pnum > page_to:
            continue
        img_meta = get_section_for_page(sections, page["pdf_page_idx"])
        for img in page["images"]:
            embed_text = prepare_image_embedding_text(img)
            if show_meta:
                payload = {
                    "language":         LANGUAGE,
                    "doc_title":        DOC_TITLE,
                    "source_file":      SOURCE_FILE,
                    "machine_name":     MACHINE_NAME,
                    "page":             pnum,
                    "chapter_num":      img_meta["chapter_num"],
                    "chapter_title":    img_meta["chapter_title"],
                    "section_title":    img_meta["section_title"],
                    "subsection_title": img_meta["subsection_title"],
                    "type":             "image",
                    "content":          embed_text,
                    "image_caption":    img.get("caption"),
                    "image_width":      img["width"],
                    "image_height":     img["height"],
                    "image_base64":     f"data:image/png;base64,... ({len(img['base64'])} zn)",
                }
                print(f"  ── PUNKT #{point_id} (image) ─────────────────────────────────────")
                for k, v in payload.items():
                    print(f"    {k}: {v!r}")
                print()
            point_id += 1


def main():
    args = sys.argv[1:]
    if not args:
        print("Użycie: python test_chunks.py <strona_od> [strona_do] [--meta]")
        sys.exit(1)
    show_meta = "--meta" in args
    nums = [a for a in args if not a.startswith("-")]
    p_from = int(nums[0])
    p_to = int(nums[1]) if len(nums) > 1 else p_from
    test_range(p_from, p_to, show_meta)


if __name__ == "__main__":
    main()
