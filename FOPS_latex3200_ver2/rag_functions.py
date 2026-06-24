"""
Logika RAG: przepisywanie zapytania, hybrid search w Qdrant, budowanie kontekstu.
Importowana przez api_server.py – bez Flask, czysto funkcjonalna.
"""
import requests as http_req
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector, Prefetch, FusionQuery, Fusion

from pdf_processing.embedder import get_model, build_sparse_vector, tokenize_pl


def rewrite_query(question: str, examples: str, model: str, ollama_host: str, history=None) -> str:
    """
    Przepisuje pytanie na krótką frazę rzeczownikową do wyszukiwania wektorowego.
    Rozwiązuje zaimki (to, on, ona) na podstawie historii rozmowy.
    Fallback: zwraca oryginalne pytanie gdy Ollama nie odpowie w 15s.
    """
    clean_q = question.replace("/no_think", "").strip()

    history_ctx = ""
    if history:
        lines = []
        for msg in history[-6:]:
            role = "Użytkownik" if msg.get("role") == "user" else "Asystent"
            lines.append(f"{role}: {msg.get('text', '')[:300]}")
        if lines:
            history_ctx = "Poprzedni kontekst rozmowy:\n" + "\n".join(lines) + "\n\n"

    if not examples or not examples.strip(): #examples pochodzą z localstorage - z panelu
        return clean_q
        prompt = (
            f"{history_ctx}"
            "Na podstawie powyższego kontekstu rozmowy przepisz poniższe pytanie na krótką frazę rzeczownikową "
            "do wyszukiwania w dokumentacji technicznej. Rozwiąż zaimki (to, on, ona, ono) na konkretne nazwy.\n"
            "Zwróć TYLKO przepisaną frazę, bez żadnego dodatkowego tekstu.\n\n"
            f"Pytanie: {clean_q}\nPrzepisane:"
        )
    else:
        prompt = (
            f"{history_ctx}"
            "Przepisz pytanie na krótką frazę rzeczownikową do wyszukiwania w dokumentacji technicznej.\n"
            "Jeśli pytanie zawiera zaimki (to, on, ona, ono), rozwiąż je na konkretne nazwy z kontekstu rozmowy.\n"
            "Zwróć TYLKO przepisaną frazę, bez żadnego dodatkowego tekstu.\n\n"
            f"Przykłady:\n{examples.strip()}\n\n"
            f"Pytanie: {clean_q}\nPrzepisane:"
        )

    try:
        resp = http_req.post(
            f"{ollama_host}/api/chat",
            headers={"ngrok-skip-browser-warning": "true"},
            json={
                "model":    model,
                "messages": [{"role": "user", "content": prompt}],
                "stream":   False,
                "think":    False,
                "options":  {"temperature": 0, "num_predict": 50},
            },
            timeout=15,
        )
        rewritten = resp.json().get("message", {}).get("content", "").strip().split("\n")[0].strip()
        return rewritten if rewritten else clean_q
    except Exception:
        return clean_q


def search_qdrant(client: QdrantClient, query: str, model_path: str, collection: str, top_k: int) -> list:
    """Hybrid search: dense + sparse prefetch, RRF fusion."""
    vector = get_model(model_path).encode([query])[0].tolist()
    sparse = build_sparse_vector(query)

    return client.query_points(
        collection_name=collection,
        prefetch=[
            Prefetch(query=vector, using="dense", limit=top_k),
            Prefetch(
                query=SparseVector(indices=sparse.indices, values=sparse.values),
                using="sparse",
                limit=top_k,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
    ).points


def build_context(results: list) -> str:
    """Formatuje wyniki Qdrantu na tekst kontekstu dla LLM z numerami cytowań [1]..[N]."""
    parts = []
    for i, r in enumerate(results, 1):
        p    = r.payload
        meta = f"strona {p.get('page', '?')} | {p.get('chapter_title', '')}"
        if p.get("section_title"):
            meta += f" > {p['section_title']}"
        if p.get("type") == "text":
            parts.append(f"[{i}] {meta}\n{p.get('content', '')}")
        else:
            caption = p.get("image_caption") or "(brak opisu)"
            parts.append(f"[{i}] {meta}\nObraz: {caption}")
    return "\n\n".join(parts)
