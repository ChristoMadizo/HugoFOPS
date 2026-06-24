"""
Dense i sparse embeddowanie tekstu.
Dense:  SentenceTransformer (384-dim, multilingual).
Sparse: TF-weighted hash (przestrzeń 30 000 dim, BM25-style).
"""
import re
import hashlib
from collections import Counter
from sentence_transformers import SentenceTransformer
from qdrant_client.http.models import SparseVector

_SPARSE_HASH_SPACE = 30000
_models: dict[str, SentenceTransformer] = {}


def get_model(model_path: str) -> SentenceTransformer:
    """Singleton per ścieżka modelu."""
    if model_path not in _models:
        _models[model_path] = SentenceTransformer(model_path)
    return _models[model_path]


def embed_texts(texts: list[str], model_path: str) -> list:
    return get_model(model_path).encode(texts, show_progress_bar=False)


def tokenize_pl(text: str) -> list[str]:
    tokens = re.findall(r'[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9]+', text.lower())
    return [t for t in tokens if len(t) > 2]


def _stable_hash(token: str) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % _SPARSE_HASH_SPACE


def build_sparse_vector(text: str, boost_text: str | None = None) -> SparseVector:
    """
    Buduje sparse vector z TF weights.
    boost_text (np. tytuł sekcji) dostaje wagę 3x – poprawia ranking nagłówków.
    """
    tokens = tokenize_pl(text or "")
    if not tokens:
        return SparseVector(indices=[0], values=[0.0])

    counts = Counter(tokens)
    total  = len(tokens)
    index_map: dict[int, float] = {}
    for token, count in counts.items():
        idx = _stable_hash(token)
        index_map[idx] = index_map.get(idx, 0.0) + count / total

    if boost_text:
        boost_tokens = tokenize_pl(boost_text)
        boost_total  = len(boost_tokens) or 1
        for token, count in Counter(boost_tokens).items():
            idx = _stable_hash(token)
            index_map[idx] = index_map.get(idx, 0.0) + 3.0 * count / boost_total

    return SparseVector(
        indices=list(index_map.keys()),
        values=[round(v, 6) for v in index_map.values()],
    )


def prepare_image_embedding_text(image: dict) -> str:
    return image.get("caption") or "obraz techniczny"
