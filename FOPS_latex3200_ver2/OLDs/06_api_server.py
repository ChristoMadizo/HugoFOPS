"""
API server dla panelu PHP (chat.php).
Endpoint: POST /ask  ->  {"question": "..."} -> {"answer": "..."}
Uruchomienie: python3 api_server.py
"""
import json
import requests as http_req
from flask import Flask, request, jsonify
from flask_cors import CORS
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector, Prefetch, FusionQuery, Fusion
from sentence_transformers import SentenceTransformer

QDRANT_HOST  = "localhost"
QDRANT_PORT  = 6333
COLLECTION   = "latex_3200_v2_PL"
EMBED_MODEL  = "/home/hugo/kontenery/backend/models/paraphrase-multilingual-MiniLM-L12-v2"

OLLAMA_HOST = "http://hzpav-35-252-88-233.run.pinggy-free.link"

def _save_ollama_host(url):
    import re as _re
    try:
        path = __file__
        src = open(path).read()
        new_src = _re.sub(r'^OLLAMA_HOST\s*=\s*".*?"', f'OLLAMA_HOST = "{url}"', src, flags=_re.MULTILINE)
        open(path, 'w').write(new_src)
    except Exception as e:
        print(f"[warn] save_ollama_host: {e}")

OLLAMA_MODEL = "qwen3:8b"
TOP_K        = 8
SCORE_THRESHOLD = 0.75
PORT         = 8011

app    = Flask(__name__)
CORS(app)
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def rewrite_query(question, examples, model, history=None):
    """Przepisuje pytanie na formę leksykalną do wyszukiwania wektorowego."""
    clean_q = question.replace("/no_think", "").strip()

    # Buduj kontekst z ostatnich 2 tur historii (rozwiązuje zaimki: "to", "ono", "on")
    history_ctx = ""
    if history:
        last_turns = history[-6:]  # max 3 tury (user+model x3)
        lines = []
        for msg in last_turns:
            role = "Użytkownik" if msg.get("role") == "user" else "Asystent"
            text = msg.get("text", "")[:300]
            lines.append(f"{role}: {text}")
        if lines:
            history_ctx = "Poprzedni kontekst rozmowy:\n" + "\n".join(lines) + "\n\n"

    if not examples or not examples.strip():
        # Nawet bez przykładów – jeśli jest historia, przepisz zaimki
        if not history_ctx:
            return clean_q
        prompt = (
            f"{history_ctx}"
            "Na podstawie powyższego kontekstu rozmowy przepisz poniższe pytanie na krótką frazę rzeczownikową "
            "do wyszukiwania w dokumentacji technicznej. Rozwiąż zaimki (to, on, ona, ono) na konkretne nazwy.\n"
            "Zwróć TYLKO przepisaną frazę, bez żadnego dodatkowego tekstu.\n\n"
            f"Pytanie: {clean_q}\n"
            "Przepisane:"
        )
    else:
        prompt = (
            f"{history_ctx}"
            "Przepisz pytanie na krótką frazę rzeczownikową do wyszukiwania w dokumentacji technicznej.\n"
            "Jeśli pytanie zawiera zaimki (to, on, ona, ono), rozwiąż je na konkretne nazwy z kontekstu rozmowy.\n"
            "Zwróć TYLKO przepisaną frazę, bez żadnego dodatkowego tekstu.\n\n"
            "Przykłady:\n"
            f"{examples.strip()}\n\n"
            f"Pytanie: {clean_q}\n"
            "Przepisane:"
        )
    try:
        resp = http_req.post(
            f"{OLLAMA_HOST}/api/chat",
            headers={"ngrok-skip-browser-warning": "true"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "think": False,
                "options": {"temperature": 0, "num_predict": 50},
            },
            timeout=15,
        )
        rewritten = resp.json().get("message", {}).get("content", "").strip().split("\n")[0].strip()
        return rewritten if rewritten else clean_q
    except Exception:
        return clean_q


def build_context(results):
    parts = []
    for i, r in enumerate(results, 1):
        p = r.payload
        meta = f"strona {p.get('page', '?')} | {p.get('chapter_title', '')}"
        if p.get("section_title"):
            meta += f" > {p['section_title']}"
        if p.get("type") == "text":
            parts.append(f"[{i}] {meta}\n{p.get('content', '')}")
        else:
            caption = p.get("image_caption") or "(brak opisu)"
            parts.append(f"[{i}] {meta}\nObraz: {caption}")
    return "\n\n".join(parts)


@app.route("/ask", methods=["POST"])
def ask():
    global OLLAMA_HOST
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    model = (data.get("model") or OLLAMA_MODEL).strip()
    if not question:
        return jsonify({"answer": "Brak pytania."}), 400
    ollama_host_from_panel = (data.get("ollama_host") or "").strip()
    if ollama_host_from_panel:
        OLLAMA_HOST = ollama_host_from_panel

    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    _ut = __import__("importlib").import_module("04_utils")
    tokenize_pl, build_sparse_vector = _ut.tokenize_pl, _ut.build_sparse_vector

    import time as _time
    t0 = _time.time()

    rewrite_examples = (data.get("rewrite_examples") or "").strip()
    history_raw = data.get("history") or []
    search_query = rewrite_query(question, rewrite_examples, model, history=history_raw)
    print(f"[timing] rewrite: {_time.time()-t0:.2f}s | query: {search_query!r}", flush=True)

    t1 = _time.time()
    vector = get_embedder().encode([search_query])[0].tolist()
    sparse = build_sparse_vector(search_query)
    sparse_indices = sparse.indices
    sparse_values  = sparse.values

    results = client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(query=vector, using="dense", limit=TOP_K),
            Prefetch(query=SparseVector(indices=sparse_indices, values=sparse_values), using="sparse", limit=TOP_K),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=TOP_K,
        with_payload=True,
    ).points
    context_results = results[:TOP_K] if results else []
    context = build_context(context_results)
    print(f"[timing] embed+qdrant: {_time.time()-t1:.2f}s", flush=True)

    system_prompt = (data.get("system_prompt") or "").strip() or (
        "Jesteś asystentem technicznym. Odpowiadasz wyłącznie na podstawie dostarczonej dokumentacji maszyn. "
        "Jeśli kontekst nie zawiera odpowiedzi, powiedz to wprost – nie wymyślaj. "
        "Odpowiadaj w języku pytania. Cytuj numery źródeł w nawiasach kwadratowych, np. [1]."
    )
    history = history_raw[-6:]  # max 3 ostatnie tury (6 wiadomości)
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        role = "assistant" if msg.get("role") == "model" else "user"
        messages.append({"role": role, "content": msg.get("text", "")})
    no_think = "/no_think" in question
    clean_question = question.replace("/no_think", "").strip()
    messages.append({"role": "user", "content": f"Kontekst z dokumentacji:\n\n{context}\n\nPytanie: {clean_question}"})

    try:
        payload = {"model": model, "messages": messages, "stream": False}
        if no_think:
            payload["think"] = False
        resp = http_req.post(
            f"{OLLAMA_HOST}/api/chat",
            headers={"ngrok-skip-browser-warning": "true"},
            json=payload,
            timeout=600,
        )
        answer = resp.json().get("message", {}).get("content", "Brak odpowiedzi.")
        print(f"[timing] ollama: {_time.time()-t0:.2f}s total", flush=True)
    except Exception as e:
        answer = f"Błąd połączenia z Ollama: {e}"

    sources = []
    for r in results:  # pełna lista 20 do tabeli źródeł
        p = r.payload
        src = {
            "id": r.id,
            "score": round(r.score, 3),
            "page": p.get("page"),
            "chapter_title": p.get("chapter_title"),
            "section_title": p.get("section_title"),
            "type": p.get("type"),
        }
        if p.get("type") == "text":
            src["content"] = p.get("content", "")
        else:
            src["image_caption"] = p.get("image_caption") or ""
            src["image_base64"] = p.get("image_base64", "")
        sources.append(src)

    return jsonify({"answer": answer, "sources": sources, "search_query": search_query, "prompt_debug": messages})


@app.route("/mem_stats", methods=["GET"])
def mem_stats():
    import subprocess, re
    result = {"runner_rss_mb": None, "runner_swap_mb": None, "free_ram_mb": None,
              "colab_vram_mb": None, "colab_ram_mb": None}
    # Statystyki zdalnego Ollama (Colab) przez /api/ps
    try:
        ps = http_req.get(f"{OLLAMA_HOST}/api/ps", timeout=3)
        models = ps.json().get("models", [])
        if models:
            m = models[0]
            vram = m.get("size_vram", 0)
            ram  = m.get("size", 0) - vram
            result["colab_vram_mb"] = vram // (1024 * 1024) if vram else None
            result["colab_ram_mb"]  = ram  // (1024 * 1024) if ram > 0 else None
    except Exception:
        pass
    # Fallback: lokalny ollama runner (gdy brak tunelu)
    try:
        pids = subprocess.check_output(["pgrep", "-f", "ollama runner"], text=True).strip().split()
        if pids:
            with open(f"/proc/{pids[0]}/status") as f:
                status = f.read()
            rss  = re.search(r"VmRSS:\s+(\d+)", status)
            swap = re.search(r"VmSwap:\s+(\d+)", status)
            if rss:  result["runner_rss_mb"]  = int(rss.group(1))  // 1024
            if swap: result["runner_swap_mb"] = int(swap.group(1)) // 1024
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as f:
            meminfo = f.read()
        free = re.search(r"MemAvailable:\s+(\d+)", meminfo)
        if free: result["free_ram_mb"] = int(free.group(1)) // 1024
    except Exception:
        pass
    try:
        with open("/proc/stat") as f:
            stat1 = f.readline().split()
        import time; time.sleep(0.2)
        with open("/proc/stat") as f:
            stat2 = f.readline().split()
        idle1  = int(stat1[4]); total1 = sum(int(x) for x in stat1[1:])
        idle2  = int(stat2[4]); total2 = sum(int(x) for x in stat2[1:])
        dt = total2 - total1
        result["cpu_percent"] = round((1 - (idle2 - idle1) / dt) * 100, 1) if dt > 0 else None
    except Exception:
        pass
    return jsonify(result)


@app.route("/config", methods=["GET"])
def get_config():
    return jsonify({"ollama_host": OLLAMA_HOST})


@app.route("/set_ollama", methods=["POST"])
def set_ollama():
    global OLLAMA_HOST
    import re as _re, os as _os
    data = request.get_json(force=True)
    new_host = (data.get("host") or "").strip().rstrip("/")
    if not new_host:
        return jsonify({"ok": False, "error": "Brak host"}), 400
    OLLAMA_HOST = new_host
    path = _os.path.abspath(__file__)
    with open(path) as f:
        src = f.read()
    src = _re.sub(r'^OLLAMA_HOST\s*=\s*"[^"]*"', f'OLLAMA_HOST = "{new_host}"', src, flags=_re.MULTILINE)
    with open(path, "w") as f:
        f.write(src)
    return jsonify({"ok": True})


@app.route("/restart", methods=["POST"])
def restart_server():
    import threading, subprocess, sys as _sys, os as _os, signal
    def _do():
        import time
        time.sleep(0.4)
        subprocess.Popen([_sys.executable] + _sys.argv,
                         cwd=_os.path.dirname(_os.path.abspath(__file__)))
        _os.kill(_os.getpid(), signal.SIGTERM)
    threading.Thread(target=_do, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/set_ollama_host", methods=["POST"])
def set_ollama_host():
    global OLLAMA_HOST
    data = request.get_json(force=True)
    url = (data.get("url") or data.get("host") or "").strip()
    if not url:
        return jsonify({"ok": False, "msg": "Brak URL"}), 400
    OLLAMA_HOST = url
    _save_ollama_host(url)
    return jsonify({"ok": True, "url": OLLAMA_HOST})


@app.route("/get_ollama_host", methods=["GET"])
def get_ollama_host():
    return jsonify({"url": OLLAMA_HOST})


if __name__ == "__main__":
    print(f"API server uruchomiony na porcie {PORT}")
    print(f"Endpoint: http://localhost:{PORT}/ask")
    app.run(host="0.0.0.0", port=PORT, debug=False)
