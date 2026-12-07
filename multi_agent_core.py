
import requests

from agents import (
    answer_agent,
    critic_agent,
    corrector_agent,
    judge_agent
)

from rag import search_rag, get_page_chunks
from agents import detect_research_conflict, evidence_based_fallback


# Локальная модель
DEFAULT_MODEL = "qwen2.5:3b"


def run_pipeline(question: str, model: str = DEFAULT_MODEL) -> dict:
    """Запускает четырёх агентов с научным RAG-контекстом."""

    question = question.strip() if isinstance(question, str) else ""

    if not question:
        return {
            "question": "",
            "initial_answer": "",
            "critique": "",
            "final_answer": "Введите вопрос.",
            "judge": {"score": 0, "reason": "Вопрос не указан."},
            "tool_steps": [],
            "sources": [],
            "status": "error"
        }

    result = {
        "question": question,
        "initial_answer": "",
        "critique": "",
        "final_answer": "",
        "judge": {"score": 0, "reason": "Оценка ещё не получена."},
        "tool_steps": [],
        "sources": [],
        "status": "processing"
    }

    try:
        # Шаг 1. Ищем научные материалы по смыслу
        sources = search_rag(question, top_k=6)
        result["sources"] = sources

        # Подготавливаем научный контекст
        context_parts = []

        for source in sources:
            context_parts.append(
                f"Источник: {source['source']}, "
                f"страница PDF {source['page']}\n"
                f"{source['text'][:1200]}"
            )

        scientific_context = "\n\n".join(context_parts)

        # Соседние фрагменты ищем только у основных найденных страниц.
        # Не берём max(page)+1: это нередко страница не из того раздела.
        # Сами найденные RAG-фрагменты сохраняются без искусственного score=0.

        # Шаг 2. Ответчик получает научные материалы.
        answer_result = answer_agent(
            question + "\n\n"
            "Научные фрагменты из RAG:\n"
            + scientific_context,
            model
        )

        result["initial_answer"] = answer_result["answer"]
        result["tool_steps"] = answer_result["steps"]

        if result["initial_answer"].startswith("Ответчик не смог"):
            result["final_answer"] = result["initial_answer"]
            result["status"] = "error"
            return result

        # Шаг 3. Критик проверяет ответ с учётом источников
        critique = critic_agent(
            question + "\n\n"
            "Научные материалы для проверки:\n"
            + scientific_context,
            result["initial_answer"],
            model
        )

        result["critique"] = critique

        # Шаг 4. Корректор исправляет ответ
        corrected = corrector_agent(
            question + "\n\n"
            "Проверенные научные фрагменты:\n"
            + scientific_context,
            result["initial_answer"],
            critique,
            model
        )

        # Страховка после Корректора: проверяем финальный текст ещё раз.
        conflict = detect_research_conflict(question, corrected, scientific_context)
        if conflict:
            corrected = evidence_based_fallback(question, scientific_context)
            result["critique"] = (result["critique"] + "\n" + conflict).strip()
        result["final_answer"] = corrected

        # Формируем список использованных RAG-фрагментов
        source_lines = []
        seen_sources = set()

        for source in sources:
            source_key = (
                source["source"],
                source["page"]
            )

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            source_lines.append(
                f"- {source['source']}, "
                f"страница PDF {source['page']}"
            )

        if source_lines:
            result["final_answer"] += (
                "\n\n"
                "Научные материалы, найденные RAG:\n"
                + "\n".join(source_lines)
            )


        # Шаг 5. Судья оценивает исправления
        result["judge"] = judge_agent(
            question,
            result["initial_answer"],
            corrected,
            model
        )

        result["status"] = "success"

    except (requests.RequestException, ValueError, OSError) as error:
        result["status"] = "error"
        result["final_answer"] = (
            result["final_answer"]
            or result["initial_answer"]
            or "Не удалось выполнить RAG-поиск или получить ответ."
        )
        result["judge"] = {
            "score": 0,
            "reason": str(error)
        }

    return result
