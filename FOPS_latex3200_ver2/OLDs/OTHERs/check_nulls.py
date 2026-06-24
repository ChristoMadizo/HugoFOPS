"""
Sprawdza kolekcję Qdrant pod kątem punktów z NULL w polach, które powinny mieć wartość.

Reguły:
  Zawsze wymagane (text i image): language, doc_title, source_file, machine_name, page, type
  Wymagane dla type=text:          content
  Wymagane dla type=image:         image_width, image_height, image_base64
"""

from qdrant_client import QdrantClient
from config import QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME

ALWAYS_REQUIRED = ["language", "doc_title", "source_file", "machine_name", "page", "type", "chapter_title"]
REQUIRED_FOR_TEXT = ["content"]
REQUIRED_FOR_IMAGE = ["image_width", "image_height", "image_base64"]

client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

problems = []
offset = None
batch_size = 100
total = 0

while True:
    result, next_offset = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=batch_size,
        offset=offset,
        with_payload=True,
        with_vectors=False,
    )
    if not result:
        break

    for point in result:
        p = point.payload or {}
        total += 1
        missing = []

        for field in ALWAYS_REQUIRED:
            if p.get(field) is None:
                missing.append(field)

        ptype = p.get("type")
        if ptype == "text":
            for field in REQUIRED_FOR_TEXT:
                if p.get(field) is None:
                    missing.append(field)
        elif ptype == "image":
            for field in REQUIRED_FOR_IMAGE:
                if p.get(field) is None:
                    missing.append(field)

        if missing:
            problems.append((point.id, ptype, missing))

    offset = next_offset
    if offset is None:
        break

print(f"Sprawdzono punktów: {total}")
print(f"Punktów z problemami: {len(problems)}")
if problems:
    print()
    for pid, ptype, missing in problems:
        print(f"  ID={pid}  type={ptype!r}  brak: {', '.join(missing)}")
else:
    print("Brak problemów – wszystkie wymagane pola mają wartości.")
