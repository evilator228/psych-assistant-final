"""Независимые быстрые проверки, не требующие Ollama и загруженного RAG-индекса."""
import sys
import types
from unittest.mock import patch

# Для локального запуска в готовом проекте tools и rag импортируются как обычно.
# При автономной проверке файлов подменяем только отсутствующие зависимости.
try:
    import tools
except ImportError:
    tools = None
if not all(hasattr(tools, name) for name in ("TOOLS", "lookup_glossary", "read_notes")):
    mock_tools = types.ModuleType("tools")
    mock_tools.TOOLS = []
    mock_tools.lookup_glossary = lambda term: f"Словарная статья: {term}"
    mock_tools.read_notes = lambda topic: f"Заметка: {topic}"
    sys.modules["tools"] = mock_tools

try:
    import rag
except ImportError:
    rag = None
if not all(hasattr(rag, name) for name in ("search_rag", "get_page_chunks")):
    mock_rag = types.ModuleType("rag")
    mock_rag.search_rag = lambda question, top_k=6: []
    mock_rag.get_page_chunks = lambda source, page: []
    sys.modules["rag"] = mock_rag

import agents
import multi_agent_core

EVIDENCE = (
    "Источник: humor_narcissism_2017.pdf.pdf, страница PDF 6\n"
    "Значимые различия в степени выраженности гелотофобии в зависимости "
    "от степени выраженности нарциссических черт не выявлены. "
    "Гипотеза о связи нарциссизма с гелотофобией не нашла подтверждения."
)
QUESTION = "Подтвердилась ли связь нарциссизма с гелотофобией?"
BAD = [
    "У людей с нарциссическими чертами гелотофобия значительно выше.",
    "Гелотофобия выражена значительно слабее у нарциссов.",
    "Гелотофобия значимо ниже у нарциссов.",
]
GOOD = "Значимых различий в выраженности гелотофобии не выявлено."

for bad in BAD:
    assert agents.detect_research_conflict(QUESTION, bad, EVIDENCE), bad
assert not agents.detect_research_conflict(QUESTION, GOOD, EVIDENCE)
assert not agents.detect_research_conflict(
    QUESTION, agents.evidence_based_fallback(QUESTION, EVIDENCE), EVIDENCE
)
assert not agents.detect_research_conflict("Как связан стресс с юмором?", BAD[0], EVIDENCE)
assert not agents.detect_research_conflict(QUESTION, BAD[0], "Источник без упоминания результатов")

with patch.object(agents, "call_model", return_value={"content": BAD[1]}):
    response = agents.answer_agent(QUESTION + "\nНаучные фрагменты из RAG:\n" + EVIDENCE, "fake")
assert "не выявлено" in response["answer"]
assert "слабее" not in response["answer"]
assert response["steps"][0]["tool_calls"] == []

with patch.object(agents, "call_model", return_value={"content": "Проблем не найдено."}):
    critique = agents.critic_agent(
        QUESTION + "\nНаучные материалы для проверки:\n" + EVIDENCE, BAD[2], "fake"
    )
assert "Фактическая ошибка" in critique

with patch.object(agents, "call_model", return_value={"content": BAD[1]}):
    corrected = agents.corrector_agent(
        QUESTION + "\nПроверенные научные фрагменты:\n" + EVIDENCE,
        BAD[1], "Проблем не обнаружено.", "fake"
    )
assert "не выявлено" in corrected

rag_results = [{"source": "humor_narcissism_2017.pdf.pdf", "page": 6,
                "text": EVIDENCE, "score": 0.62}]
with patch.object(multi_agent_core, "search_rag", return_value=rag_results), \
     patch.object(multi_agent_core, "answer_agent", return_value={"answer": BAD[2], "steps": []}), \
     patch.object(multi_agent_core, "critic_agent", return_value="Проблем не обнаружено."), \
     patch.object(multi_agent_core, "corrector_agent", return_value=BAD[1]), \
     patch.object(multi_agent_core, "judge_agent", return_value={"score": 8, "reason": "Тест"}):
    result = multi_agent_core.run_pipeline(QUESTION, "fake")
assert result["status"] == "success", result
assert "не выявлено" in result["final_answer"]
assert "слабее у нарциссов" not in result["final_answer"]
assert "страница PDF 6" in result["final_answer"]

print("7 групп проверок научной согласованности пройдены (без Ollama).")
