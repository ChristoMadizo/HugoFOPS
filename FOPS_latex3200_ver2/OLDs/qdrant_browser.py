"""
Panel do przeglądania kolekcji Qdrant + czat RAG (Ollama llama3.1:8b).
Uruchomienie: python3 qdrant_browser.py
Następnie otwórz: http://localhost:5000
"""
import json
import requests as http_req
from flask import Flask, request, render_template_string, Response, stream_with_context
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

QDRANT_HOST  = "localhost"
QDRANT_PORT  = 6333
COLLECTION   = "latex_3200_v2"
PAGE_SIZE    = 50
EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_HOST  = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"
TOP_K        = 5

app    = Flask(__name__)
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
_embedder = None

SEARCH_FIELDS = [
    "language", "doc_title", "source_file", "machine_name",
    "page", "chapter_num", "chapter_title", "section_title",
    "subsection_title", "type", "content", "image_caption",
]


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


# ── wspólne style i nav ───────────────────────────────────────────────────────

_CSS = """
* { box-sizing: border-box; }
body { font-family: monospace; font-size: 13px; margin: 0; background: #1e1e1e; color: #d4d4d4; }
nav { background: #2d2d2d; padding: 10px 20px; display: flex; gap: 20px; align-items: center;
      border-bottom: 1px solid #444; }
nav a { color: #4ec9b0; text-decoration: none; font-size: 13px; }
nav a:hover { color: #9cdcfe; }
nav a.active { color: #569cd6; font-weight: bold; border-bottom: 2px solid #569cd6; padding-bottom: 2px; }
nav .title { color: #ce9178; margin-right: 12px; }
.page-wrap { padding: 20px; }
h1 { color: #569cd6; margin-top: 0; }
a { color: #4ec9b0; text-decoration: none; }
a:hover { text-decoration: underline; }
form { background: #252526; padding: 16px; border-radius: 6px; margin-bottom: 16px; }
.row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
.field { display: flex; flex-direction: column; min-width: 200px; flex: 1; }
label { color: #9cdcfe; font-size: 11px; margin-bottom: 2px; }
input[type=text] { background: #3c3c3c; border: 1px solid #555; color: #d4d4d4;
                   padding: 4px 6px; border-radius: 3px; font-family: monospace; font-size: 12px; }
input[type=submit] { background: #0e639c; color: white; border: none; padding: 6px 16px;
                     border-radius: 3px; cursor: pointer; font-size: 13px; }
input[type=submit]:hover { background: #1177bb; }
.results { margin-top: 12px; }
.hit { background: #252526; padding: 10px 14px; margin-bottom: 6px; border-left: 3px solid #569cd6;
       border-radius: 3px; }
.hit-id { color: #b5cea8; font-size: 11px; }
.hit-meta { color: #9cdcfe; margin: 4px 0; }
.hit-content { color: #ce9178; margin-top: 4px; white-space: pre-wrap; }
.count { color: #608b4e; margin-bottom: 10px; }
.detail-box { background: #252526; padding: 16px; border-radius: 6px; }
.kv { display: flex; gap: 12px; margin-bottom: 5px; }
.key { color: #9cdcfe; min-width: 160px; }
.val { color: #ce9178; white-space: pre-wrap; word-break: break-word; }
.val-long { color: #ce9178; word-break: break-all; max-height: 120px; overflow: auto; }
.img-preview { margin-top: 12px; }
.img-preview img { max-width: 600px; border: 1px solid #555; border-radius: 3px; }
.back { margin-bottom: 14px; display: block; }
.no-results { color: #f44747; }
"""

def _nav(active):
    links = [
        ("Przeglądarka", "/", "search"),
        ("Chat", "/chat", "chat"),
    ]
    items = "".join(
        f'<a href="{url}" class="{"active" if key == active else ""}">{label}</a>'
        for label, url, key in links
    )
    return f'<nav><span class="title">● {COLLECTION}</span>{items}</nav>'


# ── szablony: przeglądarka ────────────────────────────────────────────────────

SEARCH_TPL = """<!doctype html>
<html lang="pl">
<head><meta charset="utf-8"><title>Qdrant Browser – {{ collection }}</title>
<style>{{ css }}</style></head>
<body>
{{ nav | safe }}
<div class="page-wrap">
<form method="get" action="/search">
  <div class="row">
    {% for f in fields %}
    <div class="field">
      <label>{{ f }}</label>
      <input type="text" name="{{ f }}" value="{{ params.get(f, '') }}">
    </div>
    {% endfor %}
  </div>
  <input type="submit" value="Szukaj">
  <a href="/" style="margin-left:12px; font-size:12px;">wyczyść</a>
</form>

{% if searched %}
  {% if hits %}
    <div class="count">Znaleziono: {{ hits|length }} punktów (pokazuję max {{ page_size }})</div>
    <div class="results">
    {% for h in hits %}
      <div class="hit">
        <div class="hit-id">
          <a href="/point/{{ h.id }}">#{{ h.id }}</a>
          &nbsp;·&nbsp; strona {{ h.payload.get('page','?') }}
          &nbsp;·&nbsp; <b>{{ h.payload.get('type','') }}</b>
        </div>
        <div class="hit-meta">
          [{{ h.payload.get('chapter_num','') }}] {{ h.payload.get('chapter_title','') }}
          {% if h.payload.get('section_title') %} › {{ h.payload.get('section_title') }}{% endif %}
          {% if h.payload.get('subsection_title') %} › {{ h.payload.get('subsection_title') }}{% endif %}
        </div>
        <div class="hit-content">{{ h.payload.get('content','')[:300] }}{% if h.payload.get('content','') | length > 300 %}…{% endif %}</div>
      </div>
    {% endfor %}
    </div>
  {% else %}
    <div class="no-results">Brak wyników.</div>
  {% endif %}
{% endif %}
</div>
</body></html>
"""

DETAIL_TPL = """<!doctype html>
<html lang="pl">
<head><meta charset="utf-8"><title>Punkt #{{ point.id }}</title>
<style>{{ css }}</style></head>
<body>
{{ nav | safe }}
<div class="page-wrap">
<a class="back" href="javascript:history.back()">← wróć</a>
<div class="detail-box">
  <h2 style="color:#b5cea8; margin-top:0">Punkt #{{ point.id }}</h2>
  {% for k, v in point.payload.items() %}
    {% if k == 'image_base64' %}
      <div class="kv"><div class="key">{{ k }}</div><div class="val-long">{{ v[:80] }}… ({{ v|length }} zn)</div></div>
    {% else %}
      <div class="kv"><div class="key">{{ k }}</div><div class="val">{{ v }}</div></div>
    {% endif %}
  {% endfor %}
  {% if point.payload.get('image_base64') %}
    <div class="img-preview">
      <div style="color:#9cdcfe; margin-bottom:6px; font-size:11px;">podgląd obrazu:</div>
      <img src="{{ point.payload['image_base64'] }}">
    </div>
  {% endif %}
</div>
</div>
</body></html>
"""

# ── szablon: chat ─────────────────────────────────────────────────────────────

CHAT_TPL = """<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8">
<title>Chat – {{ collection }}</title>
<style>
{{ css }}
body { display: flex; flex-direction: column; height: 100vh; }
#chat-wrap { display: flex; flex-direction: column; flex: 1; overflow: hidden; padding: 16px; gap: 12px; }
#messages { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; padding-right: 4px; }
.msg { display: flex; flex-direction: column; max-width: 85%; }
.msg.user { align-self: flex-end; }
.msg.assistant { align-self: flex-start; }
.msg-bubble { padding: 10px 14px; border-radius: 8px; white-space: pre-wrap; line-height: 1.5; }
.msg.user   .msg-bubble { background: #0e639c; color: #fff; border-bottom-right-radius: 2px; }
.msg.assistant .msg-bubble { background: #252526; color: #d4d4d4; border: 1px solid #3c3c3c;
                              border-bottom-left-radius: 2px; }
.msg-label { font-size: 10px; color: #666; margin-bottom: 3px; }
.msg.user .msg-label { text-align: right; }
.cursor { display: inline-block; width: 8px; height: 14px; background: #569cd6;
          animation: blink .7s step-end infinite; vertical-align: text-bottom; margin-left: 2px; }
@keyframes blink { 50% { opacity: 0; } }

/* źródła */
.sources { margin-top: 6px; }
.src-toggle { font-size: 11px; color: #4ec9b0; cursor: pointer; user-select: none; }
.src-toggle:hover { color: #9cdcfe; }
.src-list { display: none; margin-top: 6px; display: flex; flex-direction: column; gap: 6px; }
.src-list.open { display: flex; }
.src-item { background: #2d2d2d; border-left: 2px solid #444; padding: 8px 10px;
            border-radius: 3px; font-size: 11px; }
.src-item.img-src { border-color: #569cd6; }
.src-meta { color: #9cdcfe; margin-bottom: 4px; }
.src-score { color: #608b4e; float: right; }
.src-text { color: #ce9178; white-space: pre-wrap; }
.src-caption { color: #dcdcaa; }
.src-img { margin-top: 6px; }
.src-img img { max-width: 320px; max-height: 200px; border: 1px solid #555; border-radius: 3px;
               cursor: pointer; }
.src-img img:hover { border-color: #569cd6; }

/* lightbox */
#lightbox { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.85);
            z-index: 1000; align-items: center; justify-content: center; cursor: zoom-out; }
#lightbox.open { display: flex; }
#lightbox img { max-width: 90vw; max-height: 90vh; border: 1px solid #555; border-radius: 4px; }

/* input bar */
#input-bar { display: flex; gap: 8px; padding: 10px 0 4px; }
#input { flex: 1; background: #2d2d2d; border: 1px solid #555; color: #d4d4d4;
         padding: 8px 12px; border-radius: 6px; font-family: monospace; font-size: 13px;
         resize: none; height: 48px; line-height: 1.4; }
#input:focus { outline: none; border-color: #569cd6; }
#send-btn { background: #0e639c; color: white; border: none; padding: 0 18px;
            border-radius: 6px; cursor: pointer; font-size: 13px; white-space: nowrap; }
#send-btn:hover:not(:disabled) { background: #1177bb; }
#send-btn:disabled { background: #3c3c3c; color: #666; cursor: default; }
</style>
</head>
<body>
{{ nav | safe }}
<div id="chat-wrap">
  <div id="messages">
    <div class="msg assistant">
      <div class="msg-label">asystent</div>
      <div class="msg-bubble">Cześć! Zadaj pytanie dotyczące maszyny <b>{{ collection }}</b>.</div>
    </div>
  </div>
  <div id="input-bar">
    <textarea id="input" placeholder="Zadaj pytanie…" rows="1"></textarea>
    <button id="send-btn" onclick="sendMessage()">Wyślij ↵</button>
  </div>
</div>

<div id="lightbox" onclick="closeLightbox()">
  <img id="lightbox-img" src="">
</div>

<script>
const messagesEl = document.getElementById('messages');
const inputEl    = document.getElementById('input');
const sendBtn    = document.getElementById('send-btn');
let history = [];
let streaming = false;

inputEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function appendMessage(role, text) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + role;
  const label = document.createElement('div');
  label.className = 'msg-label';
  label.textContent = role === 'user' ? 'ty' : 'asystent';
  const bubble = document.createElement('div');
  bubble.className = 'msg-bubble';
  bubble.textContent = text;
  wrap.appendChild(label);
  wrap.appendChild(bubble);
  messagesEl.appendChild(wrap);
  scrollToBottom();
  return { wrap, bubble };
}

function addCursor(bubble) {
  const c = document.createElement('span');
  c.className = 'cursor';
  bubble.appendChild(c);
  return c;
}

function renderSources(wrap, sources) {
  if (!sources || sources.length === 0) return;
  const div = document.createElement('div');
  div.className = 'sources';

  const toggle = document.createElement('div');
  toggle.className = 'src-toggle';
  toggle.textContent = `▶ Źródła (${sources.length})`;

  const list = document.createElement('div');
  list.className = 'src-list';

  toggle.addEventListener('click', () => {
    list.classList.toggle('open');
    toggle.textContent = list.classList.contains('open')
      ? `▼ Źródła (${sources.length})`
      : `▶ Źródła (${sources.length})`;
  });

  sources.forEach((s, i) => {
    const item = document.createElement('div');
    item.className = 'src-item' + (s.type === 'image' ? ' img-src' : '');

    const meta = document.createElement('div');
    meta.className = 'src-meta';
    let metaText = `[${i+1}] ${s.type} · strona ${s.page ?? '?'}`;
    if (s.chapter_title) metaText += ` · ${s.chapter_title}`;
    if (s.section_title) metaText += ` › ${s.section_title}`;
    meta.innerHTML = metaText + `<span class="src-score"> score: ${s.score}</span>`;

    item.appendChild(meta);

    if (s.type === 'text' && s.content_preview) {
      const txt = document.createElement('div');
      txt.className = 'src-text';
      txt.textContent = s.content_preview + (s.content_preview.length >= 200 ? '…' : '');
      item.appendChild(txt);
    }

    if (s.type === 'image') {
      if (s.image_caption) {
        const cap = document.createElement('div');
        cap.className = 'src-caption';
        cap.textContent = 'Opis: ' + s.image_caption;
        item.appendChild(cap);
      }
      if (s.image_base64) {
        const imgWrap = document.createElement('div');
        imgWrap.className = 'src-img';
        const img = document.createElement('img');
        img.src = s.image_base64;
        img.title = 'Kliknij, aby powiększyć';
        img.addEventListener('click', () => openLightbox(s.image_base64));
        imgWrap.appendChild(img);
        item.appendChild(imgWrap);
      }
    }

    list.appendChild(item);
  });

  div.appendChild(toggle);
  div.appendChild(list);
  wrap.appendChild(div);
}

async function sendMessage() {
  if (streaming) return;
  const q = inputEl.value.trim();
  if (!q) return;
  inputEl.value = '';

  appendMessage('user', q);

  const { wrap, bubble } = appendMessage('assistant', '');
  const cursor = addCursor(bubble);
  sendBtn.disabled = true;
  streaming = true;
  let fullAnswer = '';
  let sourcesData = null;

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q, history: history.slice(-6) }),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const raw = line.slice(6);
        if (raw === '[DONE]') break;
        const obj = JSON.parse(raw);
        if (obj.token) {
          fullAnswer += obj.token;
          bubble.textContent = fullAnswer;
          bubble.appendChild(cursor);
          scrollToBottom();
        }
        if (obj.sources) {
          sourcesData = obj.sources;
        }
      }
    }
  } catch (e) {
    bubble.textContent = '[Błąd połączenia: ' + e.message + ']';
  }

  cursor.remove();
  if (sourcesData) renderSources(wrap, sourcesData);

  history.push({ role: 'user', content: q });
  history.push({ role: 'assistant', content: fullAnswer });

  sendBtn.disabled = false;
  streaming = false;
  inputEl.focus();
  scrollToBottom();
}

function openLightbox(src) {
  document.getElementById('lightbox-img').src = src;
  document.getElementById('lightbox').classList.add('open');
}
function closeLightbox() {
  document.getElementById('lightbox').classList.remove('open');
}
</script>
</body></html>
"""

# ── helpers ───────────────────────────────────────────────────────────────────

def fetch_all():
    all_points, offset = [], None
    while True:
        result, next_offset = client.scroll(
            collection_name=COLLECTION, limit=1000, offset=offset,
            with_payload=True, with_vectors=False,
        )
        all_points.extend(result)
        if next_offset is None:
            break
        offset = next_offset
    return all_points


def matches(payload, params):
    for field, value in params.items():
        if not value:
            continue
        if value.lower() not in str(payload.get(field) or "").lower():
            return False
    return True


def build_context(results):
    parts = []
    sources = []
    for i, r in enumerate(results, 1):
        p = r.payload
        meta = f"strona {p.get('page', '?')} | {p.get('chapter_title', '')}"
        if p.get("section_title"):
            meta += f" > {p['section_title']}"

        if p.get("type") == "text":
            parts.append(f"[{i}] typ: tekst | {meta}\n---\n{p.get('content', '')}")
        else:
            caption = p.get("image_caption") or "(brak opisu)"
            parts.append(f"[{i}] typ: obraz | {meta}\nOpis obrazu: {caption}")

        sources.append({
            "id": r.id,
            "type": p.get("type"),
            "page": p.get("page"),
            "chapter_title": p.get("chapter_title"),
            "section_title": p.get("section_title"),
            "content_preview": (p.get("content") or "")[:200],
            "image_caption": p.get("image_caption"),
            "image_base64": p.get("image_base64") if p.get("type") == "image" else None,
            "score": round(r.score, 3),
        })
    return "\n\n".join(parts), sources


# ── routes: przeglądarka ──────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(
        SEARCH_TPL, css=_CSS, nav=_nav("search"),
        collection=COLLECTION, fields=SEARCH_FIELDS,
        params={}, hits=[], searched=False, page_size=PAGE_SIZE,
    )


@app.route("/search")
def search():
    params = {f: request.args.get(f, "").strip() for f in SEARCH_FIELDS}
    has_query = any(params.values())
    hits = []
    if has_query:
        hits = [p for p in fetch_all() if matches(p.payload, params)][:PAGE_SIZE]
    return render_template_string(
        SEARCH_TPL, css=_CSS, nav=_nav("search"),
        collection=COLLECTION, fields=SEARCH_FIELDS,
        params=params, hits=hits, searched=has_query, page_size=PAGE_SIZE,
    )


@app.route("/point/<int:point_id>")
def point_detail(point_id):
    results = client.retrieve(
        collection_name=COLLECTION, ids=[point_id],
        with_payload=True, with_vectors=False,
    )
    point = results[0] if results else None
    return render_template_string(
        DETAIL_TPL, css=_CSS, nav=_nav("search"),
        collection=COLLECTION, point=point,
    )


# ── routes: chat ──────────────────────────────────────────────────────────────

@app.route("/chat")
def chat():
    return render_template_string(
        CHAT_TPL, css=_CSS, nav=_nav("chat"),
        collection=COLLECTION,
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json()
    question = (data.get("question") or "").strip()
    history  = data.get("history") or []
    if not question:
        return {"error": "empty"}, 400

    vector = get_embedder().encode([question])[0].tolist()
    results = client.search(
        collection_name=COLLECTION,
        query_vector=vector,
        limit=TOP_K,
        with_payload=True,
    )
    context, sources = build_context(results)

    system_prompt = (
        "Jesteś asystentem technicznym. Odpowiadasz wyłącznie na podstawie dostarczonej dokumentacji maszyn. "
        "Jeśli kontekst nie zawiera odpowiedzi, powiedz to wprost – nie wymyślaj. "
        "Odpowiadaj w języku pytania. Cytuj numery źródeł w nawiasach kwadratowych, np. [1]."
    )
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history[-6:]:
        messages.append(msg)
    messages.append({
        "role": "user",
        "content": f"Kontekst z dokumentacji:\n\n{context}\n\nPytanie: {question}",
    })

    def generate():
        yield f"data: {json.dumps({'sources': sources})}\n\n"
        try:
            resp = http_req.post(
                f"{OLLAMA_HOST}/api/chat",
                json={"model": OLLAMA_MODEL, "messages": messages, "stream": True},
                stream=True,
                timeout=180,
            )
            for line in resp.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                token = obj.get("message", {}).get("content", "")
                if token:
                    yield f"data: {json.dumps({'token': token})}\n\n"
                if obj.get("done"):
                    break
        except Exception as e:
            yield f"data: {json.dumps({'token': f'[Błąd Ollama: {e}]'})}\n\n"
        yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    print(f"Kolekcja: {COLLECTION}")
    print("Panel:  http://localhost:5000")
    print("Chat:   http://localhost:5000/chat")
    app.run(debug=False, port=5000)
