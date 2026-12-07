
import json
from pathlib import Path

import pandas as pd

from multi_agent_core import run_pipeline


# Основная папка проекта
PROJECT_DIR = Path(__file__).resolve().parent

QUESTIONS_PATH = PROJECT_DIR / "test_questions.json"
RESULTS_PATH = PROJECT_DIR / "evaluation_results.csv"


def evaluate():
    """Тестирует систему на контрольных вопросах."""

    # Загружаем вопросы
    with QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    results = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]

        print(f"\nВопрос {index}/{len(questions)}")
        print(question)

        # Запускаем цепочку из четырёх агентов
        result = run_pipeline(question)

        # Собираем сведения о вызовах инструментов
        tool_calls = []

        for step in result["tool_steps"]:
            for call in step["tool_calls"]:
                tool_calls.append(call)

        expected_tool = item["expected_tool"]

        # Проверяем, использовался ли нужный инструмент
        tool_used = any(
            call["name"] == expected_tool
            for call in tool_calls
        )

        # Сохраняем результат текущего вопроса
        results.append({
            "id": item["id"],
            "question": question,
            "category": item["category"],
            "expected_tool": expected_tool,
            "tool_used": tool_used,
            "status": result["status"],
            "initial_answer": result["initial_answer"],
            "critique": result["critique"],
            "final_answer": result["final_answer"],
            "judge_score": result["judge"]["score"],
            "judge_reason": result["judge"]["reason"]
        })

        print("Статус:", result["status"])
        print("Нужный инструмент использован:", tool_used)
        print("Оценка Судьи:", result["judge"]["score"])

    # Создаём таблицу с результатами
    df = pd.DataFrame(results)

    df.to_csv(
        RESULTS_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nТестирование завершено!")
    print("Результаты сохранены в evaluation_results.csv")

    # Общие показатели
    print("\nОбщая статистика:")
    print("Всего вопросов:", len(df))
    print("Успешных запусков:", (df["status"] == "success").sum())
    print("Использован ожидаемый инструмент:", df["tool_used"].sum())

    successful_scores = df.loc[
        (df["status"] == "success") & (df["judge_score"] > 0),
        "judge_score"
    ]

    if not successful_scores.empty:
        print(
            "Средняя оценка Судьи:",
            round(successful_scores.mean(), 2)
        )


if __name__ == "__main__":
    evaluate()
