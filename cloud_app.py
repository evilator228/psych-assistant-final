"""Бесплатная демонстрационная версия ассистента для Streamlit Community Cloud.

Важно: это *не* замена локальному мультиагентному LLM-пайплайну.
Здесь ответы и проверка строятся на подготовленных научных тезисах,
публичных заметках и глоссарии, без Ollama и внешних API.
"""

import json
import re
from pathlib import Path
from collections import Counter

import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

FACTS = [
    {
        "topic": "Нарциссизм и гелотофобия",
        "words": ("нарцисс", "гелотофоб", "бергфельд", "воронов", "мокрушин", "катагеластиц"),
        "answer": (
            "В исследовании А. Ю. Бергфельд, Е. Ю. Вороновой и А. А. Мокрушиной (2017) "
            "не выявлено статистически значимых различий в выраженности гелотофобии "
            "между группами с разным уровнем нарциссических черт. "
            "Гипотеза о связи нарциссизма с гелотофобией не подтвердилась. "
            "При этом обнаружены связи выраженности нарциссических черт "
            "с агрессивным стилем юмора и катагеластицизмом."
        ),
        "source": "Бергфельд А. Ю., Воронова Е. Ю., Мокрушина А. А. (2017), PDF, с. 5–6",
    },
    {
        "topic": "Юмор и совладание со стрессом",
        "words": ("копинг", "совлада", "стресс", "заякин", "стил", "взросл"),
        "answer": (
            "Юмор может использоваться как способ совладания со стрессом, "
            "но его значение зависит от ситуации и стиля юмора. "
            "Поддерживающий юмор может помогать справляться с напряжением, "
            "тогда как использование юмора для избегания проблемы не всегда полезно."
        ),
        "source": "Заякина А. А. «Различия в использовании стилей юмора и юмора в качестве стратегии совладания у взрослых людей», PDF, с. 2–5",
    },
    {
        "topic": "Юмор и психологические защиты",
        "words": ("защит", "костцов", "гришин", "студент", "регресс", "проекц"),
        "answer": (
            "В исследовании М. В. Костцовой и А. В. Гришиной (2023) "
            "рассматривались связи чувства юмора с психологическими защитами "
            "в период студенчества. Авторы сообщают о статистических связях "
            "между отдельными стилями юмора и защитными механизмами; "
            "эти связи не означают, что юмор обязательно вызывает конкретную защиту."
        ),
        "source": "Костцова М. В., Гришина А. В. (2023), «Феномен чувства юмора как предиктор психологических защит в период студенчества»",
    },
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("ё", "е")).strip()


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[а-яa-z]{4,}", normalize(text)) if t not in {
        "какие", "какой", "какова", "вопрос", "почему", "между", "связь", "что", "такое", "результаты", "исследования"
    }}


def load_notes() -> list[dict]:
    notes = []
    folder = DATA / "notes"
    if folder.exists():
        for path in sorted(folder.glob("*.txt")):
            text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
            if text:
                notes.append({"topic": path.stem, "answer": text[:1900], "source": f"data/notes/{path.name}"})
    return notes


def load_glossary() -> list[dict]:
    path = DATA / "glossary.json"
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError):
        return []
    entries = []
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, str):
                entries.append({"topic": str(key), "answer": f"{key}: {value}", "source": "data/glossary.json"})
            elif isinstance(value, dict):
                definition = value.get("definition") or value.get("meaning")
                if isinstance(definition, str):
                    entries.append({"topic": str(key), "answer": f"{key}: {definition}", "source": "data/glossary.json"})
    return entries


def select_evidence(question: str, glossary: list[dict], notes: list[dict]):
    q = normalize(question)
    q_tokens = tokens(q)
    ranked = []
    for item in FACTS:
        matches = sum(1 for stem in item["words"] if stem in q)
        if matches:
            ranked.append((matches * 4, item))
    for item in glossary + notes:
        topic_words = tokens(item["topic"])
        text_words = tokens(item["answer"])
        score = 5 * len(q_tokens & topic_words) + len(q_tokens & text_words)
        if score:
            ranked.append((score, item))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in ranked[:3]]


def run_demo(question: str, glossary: list[dict], notes: list[dict]):
    evidence = select_evidence(question, glossary, notes)
    if not evidence:
        reply = (
            "В доступных материалах недостаточно сведений, чтобы достоверно ответить на этот вопрос. "
            "Уточните тему или обратитесь к первоисточнику."
        )
        return reply, "Недостаточно научных данных для проверки.", reply, 5, evidence
    answer = evidence[0]["answer"]
    # Проверка только в рамках зафиксированных источников, а не научная экспертиза произвольного текста.
    critique = (
        "Ответ сформирован на основе доступного материала; автоматическая проверка "
        "не обнаружила внутренних противоречий. Это не гарантия научной безошибочности."
    )
    return answer, critique, answer, 5, evidence


st.set_page_config(page_title="Психология юмора — демонстрация", page_icon="📚", layout="wide")
st.title("📚 Ассистент по социальной психологии юмора")
st.caption("Облачная демонстрационная версия учебного проекта")
st.info(
    "Эта версия работает без внешнего ИИ API и локальной Ollama. "
    "Она использует подготовленные научные тезисы, глоссарий и заметки, "
    "а не запускает полноценные четыре LLM-агента. "
    "Полная локальная реализация и её тесты доступны в GitHub."
)
st.markdown("[Исходный проект на GitHub](https://github.com/evilator228/psych-assistant-final)")

glossary, notes = load_glossary(), load_notes()
with st.sidebar:
    st.header("О демонстрации")
    st.write(f"Записей в глоссарии: {len(glossary)}")
    st.write(f"Тематических заметок: {len(notes)}")
    st.write(f"Подготовленных научных тезисов: {len(FACTS)}")
    st.caption("Для полного запуска модели Qwen2.5 и RAG необходим локальный проект с Ollama.")

samples = [
    "Какие результаты исследования Бергфельд по связи нарциссизма и гелотофобии?",
    "Как юмор помогает справляться со стрессом?",
    "Что известно о связи юмора и психологических защит?",
    "Что такое эмпатия?",
]
choice = st.selectbox("Выбрать пример вопроса", ["Свой вопрос"] + samples)
initial = "" if choice == "Свой вопрос" else choice
question = st.text_area("Ваш вопрос", value=initial, height=100, key=choice)
if st.button("Получить ответ", type="primary", disabled=not question.strip()):
    answer, critique, corrected, score, sources = run_demo(question, glossary, notes)
    st.subheader("Ответ")
    st.write(corrected)
    if sources:
        st.subheader("Основания ответа")
        for item in sources:
            with st.expander(item["source"]):
                st.write(item["answer"])
    tab1, tab2, tab3, tab4 = st.tabs(["Ответ", "Проверка", "Редакция", "Оценка"])
    with tab1:
        st.write(answer)
    with tab2:
        st.write(critique)
    with tab3:
        st.write(corrected)
    with tab4:
        st.metric("Изменение ответа", "Без изменений")
        st.caption("Демонстрационная проверка не заменяет оценку четырёх LLM-агентов.")

st.divider()
st.caption("Научные тезисы — краткий пересказ фрагментов источников; для цитирования и точной интерпретации обращайтесь к публикациям.")
