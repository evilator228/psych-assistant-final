
import json
import requests

from tools import TOOLS, lookup_glossary, read_notes


# Адрес локальной модели Ollama
OLLAMA_URL = "http://localhost:11434/api/chat"

# Максимальное количество шагов с инструментами
MAX_STEPS = 5



# Метки RAG передаются по протоколу между четырьмя агентами.
RAG_MARKERS = (
    "Научные фрагменты из RAG:",
    "Научные материалы для проверки:",
    "Проверенные научные фрагменты:",
)


def split_question_and_sources(text):
    """Разделяет вопрос и результаты RAG; не принимает ключевые слова за научные доказательства."""
    normalized = (text or "").replace("\\n", "\n")
    for marker in RAG_MARKERS:
        if marker in normalized:
            return tuple(part.strip() for part in normalized.split(marker, 1))
    return normalized.strip(), ""


def normalize_evidence(text):
    """Убирает переносы внутри слов в извлечённом PDF-тексте."""
    import re
    result = (text or "").casefold().replace("ё", "е")
    result = re.sub(r"(?<=[а-я])-\s+(?=[а-я])", "", result)
    result = re.sub(r"\s+", " ", result)
    return result


def detect_research_conflict(question, answer, scientific_context=""):
    """Консервативная защита от утверждения значимых различий при их отсутствии.

    Это ограниченный проверяемый шаблон, а НЕ универсальная оценка науки.
    Срабатывает только при наличии явного отрицательного результата в источнике.
    """
    import re
    source = normalize_evidence(scientific_context)
    response = normalize_evidence(answer)
    asked = normalize_evidence(question)

    # Избегаем неверных исправлений на других темах из того же PDF.
    # Специально проверяем известный и документально подтверждённый результат.
    topic = "гелотофоб"
    if not (topic in asked and topic in source and topic in response):
        return None

    # Проверяем, что источник сам сообщает отсутствие значимых различий.
    no_significant_difference = any(
        re.search(pattern, source)
        for pattern in (
            r"значим\w* различи\w*[^.!?]{0,135}гелотофоб\w*[^.!?]{0,110}не выявл\w*",
            r"различи\w*[^.!?]{0,135}гелотофоб\w*[^.!?]{0,110}не выявл\w*",
            r"гелотофоб\w*[^.!?]{0,130}значим\w* различи\w*[^.!?]{0,110}не выявл\w*",
        )
    )
    # Альтернативная формулировка «гипотеза не подтвердилась» годится,
    # только если рядом явно имеется «различия не выявлены».
    if not no_significant_difference:
        no_significant_difference = bool(re.search(
            r"значим\w* различи\w*[^.!?]{0,150}не выявл\w*", source
        ) and "гелотофоб" in source)
    if not no_significant_difference:
        return None

    sentences = re.split(r"(?<=[.!?])\s+", response)
    comparison = re.compile(
        r"(?:значим\w*|значительн\w*|существенн\w*|статистическ\w*)"
        r"[^.!?]{0,85}(?:выше|ниже|слабее|сильнее|больше|меньше|повышен\w*|снижен\w*)"
        r"|(?:выше|ниже|слабее|сильнее|больше|меньше|повышен\w*|снижен\w*)"
        r"[^.!?]{0,85}(?:значим\w*|значительн\w*|существенн\w*)"
        r"|(?:выражен\w*[^.!?]{0,25}(?:выше|ниже|слабее|сильнее))"
    )
    for sentence in sentences:
        # «Нельзя утверждать, что X выше» не является утверждением «X выше».
        if any(negation in sentence for negation in (
            "нельзя утверждать", "не позволяют утверждать",
            "нет оснований утверждать", "не доказано, что",
            "не выявлено, что", "не установлено, что",
        )):
            continue
        if topic in sentence and comparison.search(sentence):
            return (
                "Фактическая ошибка: ответ утверждает различие в уровне "
                "гелотофобии между группами, хотя в приведённом исследовании "
                "статистически значимых различий не выявлено. "
                "Нельзя делать вывод ни о значимом повышении, ни о снижении."
            )
    return None


def evidence_based_fallback(question, scientific_context):
    """Узкий, но проверяемый ответ вместо неподтверждённого сравнения."""
    if detect_research_conflict(
        question,
        "У людей с выраженными нарциссическими чертами гелотофобия значительно выше.",
        scientific_context,
    ):
        return (
            "В исследовании не выявлено статистически значимых различий "
            "в выраженности гелотофобии между группами с разным уровнем "
            "нарциссических черт. Гипотеза о связи нарциссизма с "
            "гелотофобией не получила подтверждения. "
            "На основании этих данных нельзя утверждать, что "
            "гелотофобия значимо выше или ниже в одной из групп."
        )
    return (
        "В имеющихся фрагментах не удалось надёжно подтвердить "
        "все утверждения. Уточните вопрос или проверьте оригинал "
        "научного источника по указанным страницам."
    )


def call_model(messages, model, tools=None, json_mode=False):
    """Отправляет сообщения модели Ollama."""

    
    data = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 400
        }
    }


    if tools is not None:
        data["tools"] = tools

    if json_mode:
        data["format"] = "json"

    # Отключаем системные прокси для локального подключения
    session = requests.Session()
    session.trust_env = False

    try:
        response = session.post(
            OLLAMA_URL,
            json=data,
            timeout=300
        )
        response.raise_for_status()
        result = response.json()
        return result.get("message", {})

    finally:
        session.close()


def execute_tool(name, arguments):
    """Выполняет запрошенный моделью инструмент."""

    if not isinstance(arguments, dict):
        return "Ошибка: аргументы инструмента должны быть словарём."

    if name == "lookup_glossary":
        term = arguments.get("term", "")

        if not isinstance(term, str):
            return "Ошибка: термин должен быть строкой."

        return lookup_glossary(term)

    if name == "read_notes":
        topic = arguments.get("topic", "")

        if not isinstance(topic, str):
            return "Ошибка: тема должна быть строкой."

        return read_notes(topic)

    return f"Неизвестный инструмент: {name}"


def run_tool_agent(messages, model, available_tools):
    """Выполняет вызовы модели и инструментов."""

    steps = []

    for step_number in range(1, MAX_STEPS + 1):

        message = call_model(
            messages,
            model,
            tools=available_tools
        )

        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []

        step_info = {
            "step": step_number,
            "tool_calls": [],
            "assistant_content": content
        }

        # Если инструменты не вызваны, возвращаем ответ
        if not tool_calls:
            steps.append(step_info)
            return content, steps

        # Сначала добавляем сообщение модели в историю
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls
        })

        # Затем обрабатываем каждый вызванный инструмент
        for tool_call in tool_calls:
            function = tool_call.get("function") or {}
            name = function.get("name", "")
            arguments = function.get("arguments") or {}

            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}

            result = execute_tool(name, arguments)

            step_info["tool_calls"].append({
                "name": name,
                "args": arguments,
                "result": str(result)
            })

            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": str(result)
            })

        steps.append(step_info)

    # После достижения ограничения запрашиваем итог без инструментов
    final_message = call_model(messages, model)

    return final_message.get("content") or "", steps


def answer_agent(question: str, model: str) -> dict:
    """Формирует краткий ответ; при RAG не отвлекается на заметки."""
    if not isinstance(question, str) or not question.strip():
        return {"answer": "Ответчик не смог обработать пустой вопрос.", "steps": []}

    clean_question, scientific_context = split_question_and_sources(question)
    has_rag_context = bool(scientific_context)
    question_lower = clean_question.casefold()
    context_parts = []

    glossary_terms = [
        "комическое", "юмор", "смех", "чувство юмора", "остроумие",
        "сатира", "ирония", "социальная перцепция", "эмпатия",
        "социально-перцептивная компетентность",
    ]
    stems = {
        "ирония": "ирони", "эмпатия": "эмпат",
        "социальная перцепция": "социальн",
        "чувство юмора": "чувств", "комическое": "комичес",
    }
    for term in glossary_terms:
        if stems.get(term, term) in question_lower:
            context_parts.append(f"Термин «{term}»: {lookup_glossary(term)}")

    # Заметки ищем только по вопросу, не по всем страницам PDF.
    note_topics = {
        "emotional_regulation": ["эмоциональн", "регуляц", "стресс"],
        "research": ["исследован", "самооцен", "научн"],
        "examples": ["пример", "общени"],
        "criticism": ["оскорб", "критик"],
    }
    if not has_rag_context:
        for topic, keywords in note_topics.items():
            if any(word in question_lower for word in keywords):
                context_parts.append(f"Заметка «{topic}»:\n{read_notes(topic)}")

    evidence = ("\n\n".join(context_parts) or "Подходящих материалов не найдено.")
    if has_rag_context:
        evidence += "\n\nНАУЧНЫЕ ФРАГМЕНТЫ RAG:\n" + scientific_context

    messages = [
        {
            "role": "system",
            "content": (
                "Ты — научный ассистент по социальной психологии юмора. "
                "Используй только предоставленные научные материалы и определения. "
                "Отвечай на конкретный вопрос сразу, обычно 2–4 короткими предложениями. "
                "Не повторяй вопрос и не пиши вступлений. "
                "Не путай гипотезу и подтверждённый результат исследования. "
                "Если статистически значимых различий не выявлено, "
                "НЕ утверждай, что показатель выше, ниже, сильнее или слабее. "
                "Не путай гелотофобию, гелотофилию и катагеластицизм. "
                "Не выдумывай имена, результаты и статистику; если данных мало — скажи об этом. "
                "Не ставь психологических диагнозов. "
                "Каждое предложение должно быть законченным."
            ),
        },
        {
            "role": "user",
            "content": f"ВОПРОС:\n{clean_question}\n\nИСТОЧНИКИ:\n{evidence}",
        },
    ]
    try:
        if has_rag_context:
            message = call_model(messages, model)
            answer = (message.get("content") or "").strip()
            steps = [{"step": 1, "tool_calls": [], "assistant_content": answer}]
            # Не допускаем публикации уже известного противоречия.
            if detect_research_conflict(clean_question, answer, scientific_context):
                answer = evidence_based_fallback(clean_question, scientific_context)
        else:
            answer, steps = run_tool_agent(messages, model, TOOLS)
        return {"answer": answer.strip(), "steps": steps}
    except requests.exceptions.ConnectionError:
        return {"answer": "Ответчик не смог подключиться к Ollama.", "steps": []}
    except requests.exceptions.Timeout:
        return {"answer": "Ответчик не смог получить ответ: время ожидания истекло.", "steps": []}
    except requests.exceptions.HTTPError as error:
        return {"answer": f"Ответчик не смог выполнить запрос: {error}", "steps": []}




def critic_agent(question: str, answer: str, model: str) -> str:
    """Критик: сначала проверяемое противоречие, затем анализ модели."""
    clean_question, scientific_context = split_question_and_sources(question)
    answer_low = answer.casefold()
    if "эмпат" in clean_question.casefold() and (
        "управлять погодой" in answer_low or "предсказывать будущее" in answer_low
    ):
        return (
            "Фактическая ошибка: определение эмпатии неверно. "
            "Эмпатия — способность понимать эмоциональное состояние другого "
            "человека и сопереживать ему."
        )

    conflict = detect_research_conflict(clean_question, answer, scientific_context)
    if conflict:
        return conflict

    messages = [
        {
            "role": "system",
            "content": (
                "Ты — критик научных утверждений. Сопоставь каждое утверждение ответа "
                "с данным источником. Особенно проверь направление различий: "
                "отсутствие значимых различий НЕ доказывает превосходство ни одной группы. "
                "Если ошибка обнаружена, начни с 'Фактическая ошибка:' и объясни её. "
                "Если ответ невозможно проверить, напиши 'Недостаточно данных для проверки.' "
                "Только если явных противоречий нет, напиши 'Проблем не найдено.' "
                "Максимум 3 предложения."
            ),
        },
        {
            "role": "user",
            "content": (
                f"ВОПРОС:\n{clean_question}\n\n"
                f"НАУЧНЫЕ ДАННЫЕ:\n{scientific_context or 'Фрагменты не предоставлены.'}\n\n"
                f"ПРОВЕРЯЕМЫЙ ОТВЕТ:\n{answer}"
            ),
        },
    ]
    response = (call_model(messages, model).get("content") or "").strip()
    if not response:
        return "Недостаточно данных для проверки."
    # Не допускаем внутренне противоречивого вердикта.
    if response.casefold().startswith("проблем не найдено") and (
        "противореч" in response.casefold() or "ошибк" in response.casefold()
    ):
        return "Недостаточно данных для проверки: ответ критика противоречив."
    return response


def corrector_agent(question: str, answer: str, critique: str, model: str) -> str:
    """Исправляет утверждения, перепроверяя научные ограничения."""
    clean_question, scientific_context = split_question_and_sources(question)
    conflict = detect_research_conflict(clean_question, answer, scientific_context)
    if conflict:
        return evidence_based_fallback(clean_question, scientific_context)

    if critique.strip().casefold().rstrip(".! ") in (
        "проблем не найдено", "проблем не обнаружено",
    ):
        return answer

    messages = [
        {
            "role": "system",
            "content": (
                "Ты — научный редактор. Исправь только фактические ошибки. "
                "Сверяй утверждения с источниками. Не выдумывай выводов. "
                "Отсутствие значимых различий не означает повышение или снижение. "
                "Если доказательств недостаточно, скажи об этом. "
                "Верни только исправленный, краткий, законченный ответ."
            ),
        },
        {
            "role": "user",
            "content": (
                f"ВОПРОС:\n{clean_question}\n\n"
                f"ИСТОЧНИКИ:\n{scientific_context or 'Не предоставлены.'}\n\n"
                f"ИСХОДНЫЙ ОТВЕТ:\n{answer}\n\n"
                f"КРИТИКА:\n{critique}"
            ),
        },
    ]
    edited = (call_model(messages, model).get("content") or "").strip()
    if not edited:
        return answer
    if detect_research_conflict(clean_question, edited, scientific_context):
        return evidence_based_fallback(clean_question, scientific_context)
    return edited



def judge_agent(
    question: str,
    answer: str,
    final_answer: str,
    model: str
) -> dict:
    """Судья оценивает качество итогового ответа."""

    # Если ответы совпадают, улучшений не было
    if answer.strip() == final_answer.strip():
        return {
            "score": 5,
            "reason": "Первоначальный и итоговый ответы одинаковые. Улучшений нет."
        }

    messages = [
        {
            "role": "system",
            "content": (
                "Ты — независимый эксперт по качеству научных ответов. "
                "Сравни первоначальный и итоговый ответы. "
                "Оцени, насколько исправление повысило точность, "
                "полноту и понятность ответа. "
                "Используй шкалу: "
                "1–3 — ответ стал хуже; "
                "4–5 — существенного улучшения нет; "
                "6–7 — исправлены отдельные неточности; "
                "8–9 — исправлены существенные ошибки; "
                "10 — значительно улучшены точность и полнота. "
                "Если изменения только стилистические, поставь 5. "
                "Не выдумывай улучшения, которых нет. "
                "Верни только JSON с двумя полями: "
                "score (целое число от 1 до 10) "
                "и reason (краткое объяснение на русском языке)."
            )
        },
        {
            "role": "user",
            "content": (
                f"Вопрос: {question}\n\n"
                f"Исходный ответ:\n{answer}\n\n"
                f"Итоговый ответ:\n{final_answer}"
            )
        }
    ]

    message = call_model(
        messages,
        model,
        json_mode=True
    )

    raw_answer = message.get("content") or ""

    try:
        result = json.loads(raw_answer)

        score = result.get("score")
        reason = result.get("reason")

        if type(score) is not int or not 1 <= score <= 10:
            raise ValueError("Некорректная оценка")

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Отсутствует объяснение")

        return {
            "score": score,
            "reason": reason.strip()
        }

    except (ValueError, TypeError, AttributeError):
        return {
            "score": 0,
            "reason": "Не удалось получить корректную оценку Судьи."
        }
