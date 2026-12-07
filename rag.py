
import hashlib
import json
import math
from pathlib import Path

import requests


# Настройки RAG
PROJECT_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = PROJECT_DIR / "data" / "rag_chunks.jsonl"
INDEX_PATH = PROJECT_DIR / "data" / "rag_index.jsonl"

EMBED_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "bge-m3:latest"
BATCH_SIZE = 8


def get_embeddings(texts):
    """Получает векторы текстов от модели Ollama."""

    session = requests.Session()
    session.trust_env = False

    try:
        response = session.post(
            EMBED_URL,
            json={
                "model": EMBED_MODEL,
                "input": texts,
                "truncate": False
            },
            timeout=180
        )
        response.raise_for_status()

        vectors = response.json().get("embeddings", [])

        if len(vectors) != len(texts):
            raise ValueError(
                "Ollama вернула неправильное число векторов."
            )

        return vectors

    finally:
        session.close()


def load_jsonl(path):
    """Читает данные из файла JSONL."""

    items = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                items.append(json.loads(line))

    return items


def make_signature(chunk):
    """Создаёт подпись фрагмента для проверки изменений."""

    content = EMBED_MODEL + "\n" + chunk["text"]

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def build_index():
    """Строит векторный индекс научных фрагментов."""

    if not CHUNKS_PATH.exists():
        print("Ошибка: файл rag_chunks.jsonl не найден.")
        return

    chunks = load_jsonl(CHUNKS_PATH)

    # Читаем уже обработанные записи, если они есть
    indexed = {}

    if INDEX_PATH.exists():
        for item in load_jsonl(INDEX_PATH):
            indexed[item["id"]] = item

    # Оставляем только актуальные векторы
    valid = {}

    for chunk in chunks:
        old = indexed.get(chunk["id"])

        if (
            old
            and old.get("signature") == make_signature(chunk)
            and old.get("model") == EMBED_MODEL
            and old.get("embedding")
        ):
            valid[chunk["id"]] = old

    remaining = [
        chunk
        for chunk in chunks
        if chunk["id"] not in valid
    ]

    print("Всего фрагментов:", len(chunks))
    print("Уже обработано:", len(valid))
    print("Осталось обработать:", len(remaining))

    # Сохраняем актуальные записи
    with INDEX_PATH.open("w", encoding="utf-8") as file:
        for item in valid.values():
            file.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

    # Генерируем векторы небольшими группами
    for start in range(0, len(remaining), BATCH_SIZE):

        batch = remaining[start:start + BATCH_SIZE]
        texts = [item["text"] for item in batch]

        try:
            vectors = get_embeddings(texts)

        except (requests.RequestException, ValueError) as error:
            print("Ошибка получения эмбеддингов:", error)
            print("Уже созданные векторы сохранены.")
            return

        with INDEX_PATH.open("a", encoding="utf-8") as file:

            for chunk, vector in zip(batch, vectors):

                record = {
                    "id": chunk["id"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "model": EMBED_MODEL,
                    "signature": make_signature(chunk),
                    "embedding": vector
                }

                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

        completed = min(start + BATCH_SIZE, len(remaining))

        print(
            f"Создано новых векторов: "
            f"{completed}/{len(remaining)}"
        )

    print("\nВекторный индекс успешно создан!")
    print("Файл:", INDEX_PATH)


def cosine_similarity(a, b):
    """Считает косинусное сходство двух векторов."""

    if len(a) != len(b):
        return 0.0

    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def search_rag(question, top_k=5):
    """Находит научные фрагменты, близкие к вопросу."""

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "Векторный индекс не найден. Запустите python rag.py."
        )

    question_vector = get_embeddings([question])[0]
    records = load_jsonl(INDEX_PATH)

    results = []

    for record in records:

        if record.get("model") != EMBED_MODEL:
            continue

        similarity = cosine_similarity(
            question_vector,
            record["embedding"]
        )

        results.append({
            "source": record["source"],
            "page": record["page"],
            "text": record["text"],
            "score": similarity
        })

    # Сначала самые близкие по смыслу фрагменты
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]



def get_page_chunks(source_name, page_number):
    """Возвращает все фрагменты указанной страницы PDF."""

    if not INDEX_PATH.exists():
        return []

    records = load_jsonl(INDEX_PATH)

    chunks = [
        record
        for record in records
        if record["source"] == source_name
        and record["page"] == page_number
    ]

    return [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"]
        }
        for chunk in chunks
    ]
if __name__ == "__main__":
    build_index()
