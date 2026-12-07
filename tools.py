
import json
import re
from pathlib import Path


# Находим папку нашего проекта
PROJECT_DIR = Path(__file__).resolve().parent
GLOSSARY_PATH = PROJECT_DIR / "data" / "glossary.json"
NOTES_DIR = PROJECT_DIR / "data" / "notes"


def lookup_glossary(term: str) -> str:
    """Ищет определение психологического термина."""

    if not isinstance(term, str):
        term = ""

    term = term.strip()

    if not term:
        return "Термин  не найден в глоссарии."

    if not GLOSSARY_PATH.is_file():
        return "Файл data/glossary.json не найден."

    try:
        with GLOSSARY_PATH.open("r", encoding="utf-8") as file:
            glossary = json.load(file)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return "Не удалось прочитать глоссарий."

    if not isinstance(glossary, dict):
        return "Ошибка формата глоссария."

    # Ищем термин без учёта больших и маленьких букв
    for name, definition in glossary.items():
        if isinstance(name, str) and name.casefold() == term.casefold():
            if isinstance(definition, str):
                return definition

    return f"Термин {term} не найден в глоссарии."


def read_notes(topic: str) -> str:
    """Читает заметку по её названию."""

    if not isinstance(topic, str):
        topic = ""

    topic = topic.strip()

    # Принимаем названия с .txt и без него
    if topic.endswith(".txt"):
        topic = topic[:-4]

    # Защита от обращения к посторонним файлам
    if not re.fullmatch(r"[A-Za-z0-9_]+", topic):
        return f"Заметок по теме {topic} не найдено."

    file_path = NOTES_DIR / f"{topic}.txt"

    if not file_path.is_file():
        return f"Заметок по теме {topic} не найдено."

    try:
        text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return f"Не удалось прочитать заметку {topic}."

    if not text.strip():
        return f"Заметка {topic} пуста."

    return text


# Описываем инструменты для искусственного интеллекта
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_glossary",
            "description": "Находит определение психологического термина в глоссарии.",
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Психологический термин"
                    }
                },
                "required": ["term"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": (
                "Читает заметку по психологии юмора. "
                "Доступные темы: definition, examples, research, "
                "criticism, emotional_regulation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Название заметки без расширения .txt"
                    }
                },
                "required": ["topic"]
            }
        }
    }
]
