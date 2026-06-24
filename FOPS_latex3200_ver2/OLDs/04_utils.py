import re
from collections import Counter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance, VectorParams, PointStruct,
    SparseVector, SparseVectorParams, SparseIndexParams,
)
import importlib as _il
_cfg = _il.import_module("01_config")
globals().update({k: v for k, v in vars(_cfg).items() if not k.startswith("_")})

import hashlib

_SPARSE_HASH_SPACE = 30000

def tokenize_pl(text):
    tokens = re.findall(r'[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9]+', text.lower())
    return [t for t in tokens if len(t) > 2]

def _stable_hash(token: str) -> int:
    return int(hashlib.md5(token.encode('utf-8')).hexdigest(), 16) % _SPARSE_HASH_SPACE

def build_sparse_vector(text, boost_text=None):
    """
    Buduje sparse vector z TF weights.
    boost_text (np. tytuł sekcji) jest dodawany z wagą 3x — zwiększa score
    dla słów kluczowych z nagłówków względem długich chunków treści.
    """
    tokens = tokenize_pl(text or "")
    if not tokens:
        return SparseVector(indices=[0], values=[0.0])
    counts = Counter(tokens)
    total = len(tokens)
    index_map: dict[int, float] = {}
    for token, count in counts.items():
        idx = _stable_hash(token)
        index_map[idx] = index_map.get(idx, 0.0) + count / total
    # boost: pierwsze zdanie (tytuł sekcji w contencie) lub explicit boost_text
    if boost_text:
        boost_tokens = tokenize_pl(boost_text)
        boost_counts = Counter(boost_tokens)
        boost_total = len(boost_tokens) or 1
        for token, count in boost_counts.items():
            idx = _stable_hash(token)
            index_map[idx] = index_map.get(idx, 0.0) + 3.0 * count / boost_total
    indices = list(index_map.keys())
    values  = [round(v, 6) for v in index_map.values()]
    return SparseVector(indices=indices, values=values)

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


_STEP_RE = re.compile(r"^\s*\d+\.\s|^\s*●")

def _is_step(text):
    return bool(_STEP_RE.match(text))


def chunk_blocks(text_blocks):
    """
    Block-aware splitter:
    - Jednostka atomowa = blok PDF (nigdy nie tnie w środku bloku).
    - Consecutive bloki z krokami (cyfra+kropka lub ●) grupuje razem,
      ale tnie sekwencję na granicy bloku gdy przekracza CHUNK_SIZE.
    - Scala grupy do CHUNK_SIZE znaków.
    Zwraca listę (text, page_num) gdzie page_num = page_num pierwszego bloku w chunku.
    """
    texts = [b["text"] for b in text_blocks]
    page_nums = [b.get("page_num") for b in text_blocks]

    # 1. Podziel bloki na grupy: sekwencja kroków vs pojedynczy blok
    # Każda grupa to (text, page_num_pierwszego_bloku)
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
                if seq and seq_len + blen > CHUNK_SIZE:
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

    # 2. Scal grupy do CHUNK_SIZE
    chunks = []
    current_parts, current_len, current_page = [], 0, None

    for text, pg in groups:
        glen = len(text)
        if current_len + glen > CHUNK_SIZE and current_parts:
            chunks.append(("\n".join(current_parts), current_page))
            current_parts, current_len, current_page = [], 0, None
        if current_page is None:
            current_page = pg
        current_parts.append(text)
        current_len += glen

    if current_parts:
        chunks.append(("\n".join(current_parts), current_page))

    return chunks


def embed_texts(texts):
    return get_model().encode(texts, show_progress_bar=False)


def prepare_image_embedding_text(image):
    return image.get("caption") or "obraz techniczny"


def upload_to_qdrant(points):
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams(
            index=SparseIndexParams(on_disk=False)
        )},
    )

    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i:i + batch_size]
        )

    print(f"Uploaded {len(points)} points to '{COLLECTION_NAME}'")
