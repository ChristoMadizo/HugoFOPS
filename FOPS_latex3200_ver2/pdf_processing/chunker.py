"""
Podział bloków tekstowych PDF na chunki.
Bez dependencji na AI ani Qdrant – czysto tekstowy.
"""
import re

_STEP_RE = re.compile(r"^\s*\d+\.\s|^\s*●")


def _is_step(text):
    return bool(_STEP_RE.match(text))


def chunk_blocks(text_blocks, chunk_size=1000):
    """
    Block-aware splitter:
    - Jednostka atomowa = blok PDF (nigdy nie tnie w środku bloku).
    - Sekwencje kroków (cyfra+kropka lub ●) grupuje razem,
      tnie na granicy bloku gdy przekroczy chunk_size.
    - Scala grupy do chunk_size znaków.
    Zwraca listę (text, page_num) gdzie page_num = strona pierwszego bloku w chunku.
    """
    texts     = [b["text"] for b in text_blocks]
    page_nums = [b.get("page_num") for b in text_blocks]

    # Faza 1: podziel na atomowe grupy
    groups = []
    i = 0
    while i < len(texts):
        if _is_step(texts[i]):
            j = i
            while j < len(texts) and _is_step(texts[j]):
                j += 1
            seq, seq_len, first_idx = [], 0, i
            for k in range(i, j):
                blen = len(texts[k])
                if seq and seq_len + blen > chunk_size:
                    groups.append(("\n".join(seq), page_nums[first_idx]))
                    seq, seq_len, first_idx = [], 0, k
                seq.append(texts[k])
                seq_len += blen
            if seq:
                groups.append(("\n".join(seq), page_nums[first_idx]))
            i = j
        else:
            groups.append((texts[i], page_nums[i]))
            i += 1

    # Faza 2: scalaj grupy do chunk_size
    chunks = []
    current_parts, current_len, current_page = [], 0, None

    for text, pg in groups:
        glen = len(text)
        if current_len + glen > chunk_size and current_parts:
            chunks.append(("\n".join(current_parts), current_page))
            current_parts, current_len, current_page = [], 0, None
        if current_page is None:
            current_page = pg
        current_parts.append(text)
        current_len += glen

    if current_parts:
        chunks.append(("\n".join(current_parts), current_page))

    return chunks
