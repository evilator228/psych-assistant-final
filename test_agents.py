
from agents import (
    critic_agent,
    corrector_agent,
    judge_agent
)


MODEL = "qwen2.5:3b"

QUESTION = "Что такое эмпатия?"

WRONG_ANSWER = (
    "Эмпатия — это способность человека "
    "управлять погодой и предсказывать будущее."
)


def test_critic():
    """Проверяем обнаружение фактической ошибки."""

    critique = critic_agent(
        QUESTION,
        WRONG_ANSWER,
        MODEL
    )

    assert "проблем не найдено" not in critique.casefold()
    assert "эмпат" in critique.casefold()

    return critique


def test_corrector(critique):
    """Проверяем исправление ошибочного определения."""

    corrected = corrector_agent(
        QUESTION,
        WRONG_ANSWER,
        critique,
        MODEL
    )

    corrected_lower = corrected.casefold()

    assert "эмпат" in corrected_lower
    assert "сопереж" in corrected_lower
    assert "управлять погодой" not in corrected_lower
    assert "предсказывать будущее" not in corrected_lower

    return corrected


def test_judge(corrected):
    """Проверяем оценку существенного исправления."""

    evaluation = judge_agent(
        QUESTION,
        WRONG_ANSWER,
        corrected,
        MODEL
    )

    assert isinstance(evaluation, dict)
    assert 8 <= evaluation["score"] <= 10
    assert evaluation["reason"].strip()

    return evaluation


def test_same_answers():
    """Одинаковые ответы не должны считаться улучшением."""

    answer = "Эмпатия — способность сопереживать."

    evaluation = judge_agent(
        QUESTION,
        answer,
        answer,
        MODEL
    )

    assert evaluation["score"] == 5



def test_research_contradiction():
    """Проверяет обнаружение противоречия результатам статьи."""

    question = (
        "Результаты исследования Бергфельд. "
        "Научные материалы для проверки:\n"
        "Значимых различий в выраженности "
        "гелотофобии не выявлено. "
        "Гипотеза не подтвердилась."
    )

    wrong_answer = (
        "Исследование доказало, что у людей "
        "с выраженными нарциссическими чертами "
        "гелотофобия значительно выше."
    )

    critique = critic_agent(
        question,
        wrong_answer,
        MODEL
    )

    assert "фактическая ошибка" in critique.casefold()
    assert "не выявили" in critique.casefold()

    return critique


if __name__ == "__main__":

    print("Тест 1. Проверяем Критика...")
    critique = test_critic()
    print("Успешно!")

    print("\nТест 2. Проверяем Корректора...")
    corrected = test_corrector(critique)
    print("Успешно!")

    print("\nТест 3. Проверяем Судью...")
    evaluation = test_judge(corrected)
    print("Оценка:", evaluation["score"])

    print("\nТест 4. Проверяем одинаковые ответы...")
    test_same_answers()
    print("Успешно!")


    print("\nТест 5. Проверяем научное противоречие...")
    test_research_contradiction()
    print("Успешно!")

    print("\nВсе 5 тестов агентов успешно пройдены!")

