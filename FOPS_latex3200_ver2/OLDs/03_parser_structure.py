import re


def build_toc_index(toc):
    """
    toc: [(level, title, page_num), ...]
    Zwraca listę sekcji posortowanych wg strony:
    [{"page": int, "level": int, "title": str, "chapter_num": int|None}, ...]
    """
    sections = []
    chapter_counter = 0
    chapter_num_re = re.compile(r"^(\d+)[\.\s]")

    for level, title, page in toc:
        chapter_num = None
        if level == 1:
            m = chapter_num_re.match(title.strip())
            if m:
                chapter_num = int(m.group(1))
            else:
                chapter_counter += 1
                chapter_num = chapter_counter

        sections.append({
            "page": page,
            "level": level,
            "title": title.strip(),
            "chapter_num": chapter_num
        })

    return sections


def get_section_for_page(sections, page_num):
    """
    Zwraca metadane sekcji (chapter_title, section_title, subsection_title, chapter_num)
    dla danej strony na podstawie TOC.
    """
    chapter_title = None
    section_title = None
    subsection_title = None
    chapter_num = None

    for sec in sections:
        if sec["page"] > page_num:
            break
        if sec["page"] == page_num and sec["level"] > 1:
            continue  # mid-page section/subsection starts handled by split_blocks_by_toc
        if sec["level"] == 1:
            chapter_title = sec["title"]
            chapter_num = sec["chapter_num"]
            section_title = None
            subsection_title = None
        elif sec["level"] == 2:
            section_title = sec["title"]
            subsection_title = None
        elif sec["level"] == 3:
            subsection_title = sec["title"]

    return {
        "chapter_num": chapter_num,
        "chapter_title": chapter_title or "[Wstęp]",
        "section_title": section_title,
        "subsection_title": subsection_title
    }


_RE_DIGIT_PREFIX  = re.compile(r"^\d+\s+")      # "10 Tytuł" → "Tytuł"
_RE_LETTER_PREFIX = re.compile(r"^[a-z] ")     # "a Tytuł" (z "A\nTytuł") → "Tytuł"

def _normalize(text):
    return " ".join(text.split()).lower()

def _normalize_block(text):
    """Zwraca (norm, stripped) — stripped to wariant bez wiodącego prefiksu cyfry lub litery."""
    norm = _normalize(text)
    stripped = _RE_DIGIT_PREFIX.sub("", norm)
    if stripped == norm:
        stripped = _RE_LETTER_PREFIX.sub("", norm)
    return norm, stripped

def _has_digit_prefix(text):
    """Czy blok zaczyna się od numeru rozdziału (np. '10\nTytuł')."""
    return bool(re.match(r"^\d+\s", _normalize(text)))


def _update_meta(meta, section):
    """Zwraca nowe meta po wejściu w sekcję danego poziomu."""
    meta = dict(meta)
    if section["level"] == 1:
        meta["chapter_title"] = section["title"]
        meta["chapter_num"]   = section["chapter_num"]
        meta["section_title"] = None
        meta["subsection_title"] = None
    elif section["level"] == 2:
        meta["section_title"] = section["title"]
        meta["subsection_title"] = None
    elif section["level"] == 3:
        meta["subsection_title"] = section["title"]
    return meta


def _fix_boundaries_chapter_num(boundaries, blocks):
    """
    Dla granic level=1: jeśli blok nie ma cyfrowego prefiksu (np. 'Glosariusz', 'A\nKomunikaty')
    → chapter_num = None (to appendiks/backmatter, nie numerowany rozdział).
    """
    fixed = {}
    for i, sec in boundaries.items():
        if sec["level"] == 1 and not _has_digit_prefix(blocks[i]["text"]):
            sec = dict(sec)
            sec["chapter_num"] = None
        fixed[i] = sec
    return fixed


def split_all_blocks_by_toc(all_blocks, sections):
    """
    Dzieli WSZYSTKIE bloki dokumentu na grupy wg granic TOC — bez respektowania granic stron.
    Każdy blok musi mieć pola 'page_num' i 'pdf_page_idx' (dodane przez pdf_extractor).
    Zwraca: [(meta, [blocks]), ...]
    """
    if not all_blocks:
        return []

    page_to_sections = {}
    for sec in sections:
        page_to_sections.setdefault(sec["page"], []).append(sec)

    boundaries = {}  # block_idx -> section
    for i, block in enumerate(all_blocks):
        page_secs = page_to_sections.get(block["pdf_page_idx"], [])
        if not page_secs:
            continue
        title_map = {_normalize(s["title"]): s for s in page_secs}
        norm, norm_stripped = _normalize_block(block["text"])
        matched = title_map.get(norm) or title_map.get(norm_stripped)
        if matched:
            boundaries[i] = matched
        else:
            for candidate in (norm, norm_stripped):
                for title_norm, sec in title_map.items():
                    if len(candidate) >= 12 and title_norm.startswith(candidate):
                        boundaries[i] = sec
                        break
                if i in boundaries:
                    break

    boundaries = _fix_boundaries_chapter_num(boundaries, all_blocks)

    base_meta = get_section_for_page(sections, all_blocks[0]["pdf_page_idx"])
    groups = []
    current_meta = base_meta
    current_blocks = []

    for i, block in enumerate(all_blocks):
        if i in boundaries:
            if current_blocks:
                groups.append((current_meta, current_blocks))
            current_meta = _update_meta(current_meta, boundaries[i])
            current_blocks = [block]
        else:
            current_blocks.append(block)

    if current_blocks:
        groups.append((current_meta, current_blocks))

    return groups


def split_blocks_by_toc(text_blocks, sections, pdf_page_idx, base_meta):
    """
    Dzieli bloki strony na grupy wg granic TOC (chapter/section/subsection).
    Każda grupa dostaje własne meta — żaden chunk nie przekracza granicy sekcji.

    Dopasowanie: normalizacja whitespace + exact match lub prefix (dla tytułów
    wieloliniowych rozbitych na kilka bloków).

    Zwraca: [(meta, [blocks]), ...]
    """
    sections_on_page = [s for s in sections if s["page"] == pdf_page_idx]

    if not sections_on_page:
        return [(base_meta, text_blocks)]

    # słownik: znormalizowany tytuł → sekcja
    title_map = {_normalize(s["title"]): s for s in sections_on_page}

    # znajdź indeksy bloków będących nagłówkami
    boundaries = {}  # block_idx → section
    for i, block in enumerate(text_blocks):
        norm, norm_stripped = _normalize_block(block["text"])
        matched = title_map.get(norm) or title_map.get(norm_stripped)
        if matched:
            boundaries[i] = matched
        else:
            for candidate in (norm, norm_stripped):
                for title_norm, sec in title_map.items():
                    if len(candidate) >= 12 and title_norm.startswith(candidate):
                        boundaries[i] = sec
                        break
                if i in boundaries:
                    break

    if not boundaries:
        return [(base_meta, text_blocks)]

    boundaries = _fix_boundaries_chapter_num(boundaries, text_blocks)

    # podziel bloki na grupy
    groups = []
    current_meta = base_meta
    current_blocks = []

    for i, block in enumerate(text_blocks):
        if i in boundaries:
            if current_blocks:
                groups.append((current_meta, current_blocks))
            current_meta = _update_meta(current_meta, boundaries[i])
            current_blocks = [block]
        else:
            current_blocks.append(block)

    if current_blocks:
        groups.append((current_meta, current_blocks))

    return groups


