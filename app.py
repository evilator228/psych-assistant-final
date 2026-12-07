
import streamlit as st
import pandas as pd
import requests

from multi_agent_core import run_pipeline, DEFAULT_MODEL


# Настройки страницы
st.set_page_config(
    page_title="ИИ-ассистент по психологии юмора",
    page_icon="🧠",
    layout="wide"
)


# Проверяем доступность локальной модели
def check_ollama():
    session = requests.Session()
    session.trust_env = False

    try:
        response = session.get(
            "http://localhost:11434/api/tags",
            timeout=3
        )
        return response.status_code == 200

    except requests.exceptions.RequestException:
        return False

    finally:
        session.close()


# Сохраняем результаты между обновлениями страницы
if "result" not in st.session_state:
    st.session_state.result = None

if "history" not in st.session_state:
    st.session_state.history = []


# Заголовок приложения
st.title("🧠 Мультиагентный ИИ-ассистент")
st.subheader("Социальная психология юмора")

st.caption(
    "Научная основа: Т. В. Семенова, "
    "«Социальная психология комического», 2014."
)


# Боковая панель
with st.sidebar:
    st.header("⚙️ Настройки")

    model = st.text_input(
        "Модель Ollama",
        value=DEFAULT_MODEL
    )

    st.divider()

    st.subheader("Система агентов")

    st.write("1. Ответчик — формирует ответ")
    st.write("2. Критик — проверяет точность")
    st.write("3. Корректор — исправляет ошибки")
    st.write("4. Судья — оценивает результат")

    st.divider()

    if check_ollama():
        st.success("Ollama подключена")
    else:
        st.warning(
            "Ollama недоступна. "
            "Для генерации ответов запустите Ollama."
        )

    if st.button("🗑️ Очистить историю"):
        st.session_state.history = []
        st.session_state.result = None
        st.rerun()


# Основные вкладки
tab_chat, tab_evaluation = st.tabs([
    "💬 Чат",
    "📊 Оценка"
])


# Первая вкладка — чат
with tab_chat:
    st.header("Задайте вопрос ассистенту")

    st.write(
        "Вы можете спросить о юморе, иронии, "
        "смехе, остроумии, социальной перцепции "
        "и психологических исследованиях комического."
    )

    with st.form("question_form"):
        question = st.text_area(
            "Ваш вопрос",
            placeholder="Например: Что такое чувство юмора?",
            height=110
        )

        submitted = st.form_submit_button(
            "Получить ответ",
            type="primary"
        )

    if submitted:
        if not question.strip():
            st.warning("Сначала введите вопрос.")

        elif not check_ollama():
            st.error(
                "Не удалось подключиться к Ollama. "
                "Запустите локальную модель и повторите попытку."
            )

        else:
            with st.spinner("Четыре агента анализируют вопрос..."):
                try:
                    result = run_pipeline(
                        question,
                        model=model
                    )

                    st.session_state.result = result

                    st.session_state.history.append(result)

                except Exception as error:
                    st.error(
                        f"Произошла ошибка при обработке: {error}"
                    )

    result = st.session_state.result

    if result:
        st.divider()

        st.subheader("Ответ ассистента")

        if result["status"] == "success":
            st.success("Анализ завершён")
        else:
            st.warning(
                "Не все этапы анализа удалось завершить."
            )

        
        st.write(result["final_answer"])

        # Научные источники, найденные RAG
        sources = result.get("sources", [])

        if sources:
            st.subheader("📚 Научные источники RAG")

            st.caption(
                "Ниже показаны фрагменты научных работ, "
                "найденные системой по смыслу вопроса."
            )

            for number, source in enumerate(sources, start=1):
                title = (
                    f"{number}. {source['source']} — "
                    f"страница PDF {source['page']}"
                )

                with st.expander(title):
                    st.write(source["text"])

                    st.caption(
                        f"Семантическое сходство: "
                        f"{source['score']:.3f}"
                    )

        with st.expander("Посмотреть первоначальный ответ"):
            st.write(result["initial_answer"])


    if st.session_state.history:
        st.divider()
        st.subheader("История вопросов")

        for item in reversed(st.session_state.history):
            with st.expander(item["question"]):
                st.write(item["final_answer"])


# Вторая вкладка — оценка
with tab_evaluation:
    st.header("Анализ работы ИИ-агентов")

    result = st.session_state.result

    if result is None:
        st.info(
            "Сначала задайте вопрос во вкладке «Чат»."
        )

    else:
        st.subheader("Вопрос")
        st.write(result["question"])

        st.divider()

        # Три колонки для основных этапов
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### 🤖 Ответчик")
            st.write(result["initial_answer"])

        with col2:
            st.markdown("### 🔍 Критик")
            if result["critique"]:
                st.write(result["critique"])
            else:
                st.info("Замечаний пока нет.")

        with col3:
            st.markdown("### ✍️ Корректор")
            st.write(result["final_answer"])

        st.divider()

        st.subheader("⚖️ Судья")

        score = result["judge"]["score"]
        reason = result["judge"]["reason"]

        if score > 0:
            st.metric(
                "Оценка улучшения ответа",
                f"{score}/10"
            )

            # Показываем результат на шкале
            st.progress(score / 10)

        else:
            st.warning("Оценка пока недоступна.")

        st.write("Объяснение:", reason)

        st.divider()

        st.subheader("🛠️ Использование инструментов")

        tool_rows = []

        for step in result["tool_steps"]:
            for call in step["tool_calls"]:
                tool_rows.append({
                    "Шаг": step["step"],
                    "Инструмент": call["name"],
                    "Аргументы": str(call["args"]),
                    "Результат": str(call["result"])[:300]
                })

        if tool_rows:
            df = pd.DataFrame(tool_rows)
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info(
                "При ответе инструменты не вызывались."
            )

        with st.expander("Полные данные выполнения"):
            st.json(result)
