
import json
import re
from pathlib import Path

from pypdf import PdfReader


# Основные папки проекта
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

SOURCES_DIR = DATA_DIR / "sources"
TEXT_DIR = DATA_DIR / "parsed_sources"
CHUNKS_PATH = DATA_DIR / "rag_chunks.jsonl"

# Размеры текстовых фрагментов
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def split_text(text):
    """Разделяет текст на фрагменты с перекрытием."""

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def parse_sources():
    """Обрабатывает все PDF в папке sources."""

    if not SOURCES_DIR.exists():
        print("Ошибка: папка data/sources не найдена.")
        return

    # Ищем все PDF-файлы
    pdf_files = sorted(SOURCES_DIR.glob("*.pdf"))

    if not pdf_files:
        print("Ошибка: в папке sources нет PDF-файлов.")
        return

    TEXT_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    total_characters = 0

    print(f"Найдено PDF-документов: {len(pdf_files)}")

    for pdf_path in pdf_files:

        print(f"\nОбрабатывается: {pdf_path.name}")

        try:
            reader = PdfReader(str(pdf_path))
        except Exception as error:
            print(f"Ошибка чтения PDF: {error}")
            continue

        document_pages = []
        document_chunks = []
        document_characters = 0

        for page_number, page in enumerate(
            reader.pages, start=1
        ):

            try:
                text = page.extract_text() or ""
            except Exception as error:
                print(
                    f"Ошибка на странице {page_number}: {error}"
                )
                continue

            # Убираем лишние пробелы и переносы строк
            text = re.sub(r"\s+", " ", text).strip()

            if not text:
                continue

            document_characters += len(text)

            document_pages.append(
                f"=== Страница PDF {page_number} ===\n{text}"
            )

            # Разделяем страницу на небольшие фрагменты
            page_chunks = split_text(text)

            for chunk_number, chunk in enumerate(
                page_chunks, start=1
            ):

                document_chunks.append({
                    "id": (
                        f"{pdf_path.stem}_"
                        f"p{page_number}_"
                        f"c{chunk_number}"
                    ),
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": chunk
                })

        # Сохраняем извлечённый текст документа
        if document_pages:
            txt_path = TEXT_DIR / f"{pdf_path.stem}.txt"

            txt_path.write_text(
                "\n\n".join(document_pages),
                encoding="utf-8"
            )

        all_chunks.extend(document_chunks)
        total_characters += document_characters

        print(f"Страниц в PDF: {len(reader.pages)}")
        print(f"Извлечено символов: {document_characters}")
        print(f"Создано фрагментов: {len(document_chunks)}")

    # Проверяем минимальный объём данных
    if total_characters < 5000:
        print(
            "\nОшибка: извлечено менее 5000 символов. "
            "Индекс не создан."
        )
        return

    # Сохраняем все фрагменты в один JSONL-файл
    with CHUNKS_PATH.open("w", encoding="utf-8") as file:

        for chunk in all_chunks:
            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nОбработка завершена!")
    print(f"Всего символов: {total_characters}")
    print(f"Всего фрагментов: {len(all_chunks)}")
    print(f"Файл: {CHUNKS_PATH}")


if __name__ == "__main__":
    parse_sources()
