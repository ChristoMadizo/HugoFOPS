"""
Flask API server dla panelu PHP (kolekcja_panel.php → chat.php → tutaj).
Endpoint główny: POST /ask  →  {question, ...} → {answer, sources, search_query, prompt_debug}

Uruchomienie:  python3 api_server.py
Systemd:       systemctl --user restart rag-api
"""
import os
import re as _re
import time as _time
import subprocess
import threading
import signal
import sys

import requests as http_req
from flask import Flask, request, jsonify
from flask_cors import CORS
from qdrant_client import QdrantClient

import configs.latex3200 as cfg
from rag_functions import rewrite_query, search_qdrant, build_context

OLLAMA_HOST = "http://gfkrq-34-50-175-157.run.pinggy-free.link"

app    = Flask(__name__)
CORS(app)
client = QdrantClient(host=cfg.QDRANT_HOST, port=cfg.QDRANT_PORT)


# ── Szybki rewrite (zwraca tylko search_query, ~2s) ───────────────────────────

@app.route("/rewrite", methods=["POST"])
def rewrite_endpoint():
    global OLLAMA_HOST
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"search_query": question})
    model = (data.get("model") or cfg.OLLAMA_MODEL).strip()
    host_override = (data.get("ollama_host") or "").strip()
    if host_override:
        OLLAMA_HOST = host_override
    history_raw = data.get("history") or []
    rewrite_examples = (data.get("rewrite_examples") or "").strip()
    sq = rewrite_query(question, rewrite_examples, model, OLLAMA_HOST, history=history_raw)
    return jsonify({"search_query": sq})


# ── Główny endpoint RAG ────────────────────────────────────────────────────────

@app.route("/ask", methods=["POST"])
def ask():
    global OLLAMA_HOST
    data     = request.get_json(force=True)

    #pobierania pytanie usera
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"answer": "Brak pytania."}), 400

    #pobiera adres tunelu pinggy
    model    = (data.get("model") or cfg.OLLAMA_MODEL).strip()
    host_override = (data.get("ollama_host") or "").strip()
    if host_override:
        OLLAMA_HOST = host_override

    t0 = _time.time()

    #pobiera historię sesji
    history_raw     = data.get("history") or []
    rewrite_examples = (data.get("rewrite_examples") or "").strip()

    #transformuje zapytanie (lub przyjmuje gotowe z /rewrite)
    search_query = (data.get("search_query") or "").strip()
    if not search_query:
        search_query = rewrite_query(question, rewrite_examples, model, OLLAMA_HOST, history=history_raw)
    print(f"[timing] rewrite: {_time.time()-t0:.2f}s | query: {search_query!r}", flush=True)

    t1      = _time.time()


    #search_qdrant
    results = search_qdrant(client, search_query, cfg.EMBEDDING_MODEL, cfg.COLLECTION_NAME, cfg.TOP_K)
    context = build_context(results[:cfg.TOP_K])
    print(f"[timing] embed+qdrant: {_time.time()-t1:.2f}s", flush=True)

    system_prompt = (data.get("system_prompt") or "").strip() or (
        "Jesteś asystentem technicznym. Odpowiadasz wyłącznie na podstawie dostarczonej dokumentacji maszyn. "
        "Jeśli kontekst nie zawiera odpowiedzi, powiedz to wprost – nie wymyślaj. "
        "Odpowiadaj w języku pytania. "
        "Cytuj numery źródeł w nawiasach kwadratowych, np. [1]."
    )

    no_think      = "/no_think" in question
    clean_question = question.replace("/no_think", "").strip()

    messages = [{"role": "system", "content": system_prompt}]
    for msg in history_raw:
        role = "assistant" if msg.get("role") == "model" else "user"
        messages.append({"role": role, "content": msg.get("text", "")})
    messages.append({"role": "user", "content": f"Kontekst z dokumentacji:\n\n{context}\n\nPytanie: {clean_question}"})

    try:
        payload = {"model": model, "messages": messages, "stream": False}
        if no_think:
            payload["think"] = False
        resp   = http_req.post(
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
    for r in results:
        p   = r.payload
        src = {
            "id":            r.id,
            "score":         round(r.score, 3),
            "page":          p.get("page"),
            "chapter_title": p.get("chapter_title"),
            "section_title": p.get("section_title"),
            "type":          p.get("type"),
        }
        if p.get("type") == "text":
            src["content"] = p.get("content", "")
        else:
            src["image_caption"] = p.get("image_caption") or ""
            src["image_base64"]  = p.get("image_base64", "")
        sources.append(src)

    return jsonify({"answer": answer, "sources": sources, "search_query": search_query, "prompt_debug": messages})


# ── Monitoring ─────────────────────────────────────────────────────────────────

@app.route("/mem_stats", methods=["GET"])
def mem_stats():
    result = {
        "runner_rss_mb": None, "runner_swap_mb": None, "free_ram_mb": None,
        "colab_vram_mb": None, "colab_ram_mb":   None,
    }
    try:
        ps     = http_req.get(f"{OLLAMA_HOST}/api/ps", timeout=3)
        models = ps.json().get("models", [])
        if models:
            m    = models[0]
            vram = m.get("size_vram", 0)
            ram  = m.get("size", 0) - vram
            result["colab_vram_mb"] = vram // (1024 * 1024) if vram else None
            result["colab_ram_mb"]  = ram  // (1024 * 1024) if ram > 0 else None
    except Exception:
        pass
    try:
        pids = subprocess.check_output(["pgrep", "-f", "ollama runner"], text=True).strip().split()
        if pids:
            with open(f"/proc/{pids[0]}/status") as f:
                status = f.read()
            rss  = _re.search(r"VmRSS:\s+(\d+)",  status)
            swap = _re.search(r"VmSwap:\s+(\d+)", status)
            if rss:  result["runner_rss_mb"]  = int(rss.group(1))  // 1024
            if swap: result["runner_swap_mb"] = int(swap.group(1)) // 1024
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as f:
            meminfo = f.read()
        free = _re.search(r"MemAvailable:\s+(\d+)", meminfo)
        if free:
            result["free_ram_mb"] = int(free.group(1)) // 1024
    except Exception:
        pass
    try:
        with open("/proc/stat") as f:
            stat1 = f.readline().split()
        _time.sleep(0.2)
        with open("/proc/stat") as f:
            stat2 = f.readline().split()
        idle1, total1 = int(stat1[4]), sum(int(x) for x in stat1[1:])
        idle2, total2 = int(stat2[4]), sum(int(x) for x in stat2[1:])
        dt = total2 - total1
        result["cpu_percent"] = round((1 - (idle2 - idle1) / dt) * 100, 1) if dt > 0 else None
    except Exception:
        pass
    return jsonify(result)


# ── Zarządzanie hostem Ollamy ──────────────────────────────────────────────────

@app.route("/get_ollama_host", methods=["GET"])
def get_ollama_host():
    return jsonify({"url": OLLAMA_HOST})


@app.route("/set_ollama_host", methods=["POST"])
def set_ollama_host():
    """Zmienia OLLAMA_HOST tylko w pamięci (szybka zmiana bez restartu)."""
    global OLLAMA_HOST
    url = (request.get_json(force=True).get("url") or "").strip()
    if not url:
        return jsonify({"ok": False, "msg": "Brak URL"}), 400
    OLLAMA_HOST = url
    return jsonify({"ok": True, "url": OLLAMA_HOST})


@app.route("/set_ollama", methods=["POST"])
def set_ollama():
    """Zmienia OLLAMA_HOST w pamięci i zapisuje do pliku api_server.py (persystencja przez restart)."""
    global OLLAMA_HOST
    data     = request.get_json(force=True)
    new_host = (data.get("host") or data.get("url") or "").strip().rstrip("/")
    if not new_host:
        return jsonify({"ok": False, "error": "Brak host"}), 400
    OLLAMA_HOST = new_host
    path = os.path.abspath(__file__)
    with open(path) as f:
        src = f.read()
    src = _re.sub(r'^OLLAMA_HOST\s*=\s*(?:cfg\.OLLAMA_HOST|"[^"]*")', f'OLLAMA_HOST = "{new_host}"', src, flags=_re.MULTILINE)
    with open(path, "w") as f:
        f.write(src)
    return jsonify({"ok": True})


@app.route("/config", methods=["GET"])
def get_config():
    return jsonify({"ollama_host": OLLAMA_HOST})


# ── Restart serwera ────────────────────────────────────────────────────────────

@app.route("/restart", methods=["POST"])
def restart_server():
    def _do():
        _time.sleep(0.4)
        os.execv(sys.executable, [sys.executable] + sys.argv)
    threading.Thread(target=_do, daemon=True).start()
    return jsonify({"ok": True})


# ── Start ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"API server uruchomiony na porcie {cfg.PORT}")
    print(f"Endpoint: http://localhost:{cfg.PORT}/ask")
    app.run(host="0.0.0.0", port=cfg.PORT, debug=False)
