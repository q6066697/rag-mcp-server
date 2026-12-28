# Spec: search_documents (MCP tool)

нструмент: search_documents(query: str, top_k: int = 5) -> list[dict]
азначение: гибридный поиск (dense + BM25 + RRF k=60), агрегация до уровня документа.
Сценарии фиксируют целевое поведение; расхождения с кодом закрываются тестами и правками по этой спеке.

## Сценарии (Given/When/Then)

### S1. бычный запрос
Given проиндексированный корпус (data/*.md)
When вызван search_documents("что такое RRF", top_k=3)
Then возвращено ≤3 документов с doc_id, title, snippet; порядок по fusion-score; без дублей doc_id.

### S2. устой запрос
Given проиндексированный корпус
When вызван search_documents("", top_k=5)
Then возвращён пустой список; сервер не падает, стектрейс клиенту не уходит.

### S3. ет совпадений
Given проиндексированный корпус
When вызван search_documents("запрос без совпадений xyzzy", top_k=5)
Then возвращён пустой список (не ошибка).

### S4. top_k вне диапазона
Given проиндексированный корпус
When вызван search_documents("rag", top_k=0)
Then понятная ошибка валидации; поведение зафиксировано тестом.

### S5. ндекс не построен
Given непостроенный индекс
When вызван search_documents("rag")
Then понятная ошибка "index not built" (через _require_index), без падения сервера.

### S6. онтракт ответа
Given любой успешный вызов
Then каждый элемент — dict с doc_id, title, snippet; snippet ≤280 символов; набор ключей стабилен (JSON-схема для MCP-клиента не ломается).

## Тесты
tests/test_server.py — по тесту на сценарий S1–S6, моки внешних вызовов (pytest-mock), без реальных ключей.
