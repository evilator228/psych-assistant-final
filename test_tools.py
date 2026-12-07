
from tools import lookup_glossary, read_notes


# Тест 1. Поиск существующего термина
def test_existing_term():
    result = lookup_glossary("юмор")
    assert "Форма восприятия" in result


# Тест 2. Поиск несуществующего термина
def test_missing_term():
    result = lookup_glossary("несуществующий термин")
    assert "не найден" in result


# Тест 3. Поиск с пустой строкой
def test_empty_term():
    result = lookup_glossary("")
    assert "не найден" in result


# Тест 4. Поиск без учёта регистра
def test_uppercase_term():
    result = lookup_glossary("ЮМОР")
    assert "Форма восприятия" in result


# Тест 5. Чтение существующей заметки
def test_existing_note():
    result = read_notes("definition")
    assert "комическое" in result.lower()


# Тест 6. Чтение несуществующей заметки
def test_missing_note():
    result = read_notes("unknown_topic")
    assert "не найдено" in result


# Тест 7. Чтение заметки об эмоциональной регуляции
def test_emotional_regulation_note():
    result = read_notes("emotional_regulation")
    assert "саморегуляции" in result.lower()


# Запускаем все тесты последовательно
if __name__ == "__main__":
    test_existing_term()
    test_missing_term()
    test_empty_term()
    test_uppercase_term()
    test_existing_note()
    test_missing_note()
    test_emotional_regulation_note()

    print("Все 7 тестов успешно пройдены!")
