# Полные очищенные трейсы исследования AR-03

Экспорт завершённой кампании `main-01` из штатной Hermes SessionDB. Сохранены все 24 сессии и все 1668 нативных сообщений: основные и продолженные исследовательские запуски, делегированные агенты, сообщения user/assistant/tool, полные tool calls и результаты, reasoning, признаки active/compacted и связи родителей. Это полная история сообщений с описанными ниже редакциями, а не выборка удачных ответов или итоговое резюме.

Первое чтение: [журнал выводов](../board/findings/log.md), [ревью победителя S08](../board/reviews/review-S08.md), [точный снимок S08](../../../ways/S08/). Машинный индекс — [index.json](index.json); полные системные инструкции — [system-prompts.json](system-prompts.json); исходный учёт по сессиям — [model-usage.json](model-usage.json).

## Формат и порядок

Каждая строка `part-*.jsonl` — полная строка таблицы messages с исходными именами полей и дополнительным `_export_redactions`. Строки каждой сессии идут по нативному messages.id; timestamp, display_order, message_uid и связи tool_call_id сохранены. Ни active=false, ни compacted=true не исключаются. Привязка продолжений и делегирования находится в index.json; сообщения родителей намеренно не дублируются в дочерних файлах. Каждый shard меньше 2 МБ. Сессии без сообщений остаются в индексе с пустым списком shards.

JSON-строки в content/tool_calls/arguments сохранены строками; если внутри требовалась редакция, вложенный JSON сериализован заново. Удалённые значения заменены явными маркерами, сообщение и его место в последовательности сохранены. Данные не заменялись пересказом.

## Что удалено

Исключены фактические ключи и bearer/submit/admin credentials, изображения и длинные base64/binary blobs, бинарные display_identity, конкретные абсолютные пути хоста, а также непустые закрытые payload/метрики в ответах private-directed инструментов. Для каждого сообщения перечислены типы и количество редакций; общие счётчики — в index.json. Маркер `<HOST_PATH>` обозначает удалённое местоположение на компьютере оператора. Контейнерные `/workspace/...` и `/opt/arena/...` сохранены: `/workspace/cases/ar-03/campaigns/main-01/ways/cand08-widebands` соответствует опубликованному каноническому `cases/ar-03/ways/S08`; остальные candNN сопоставляются с SNN через history.json и журнал board.

В экспорт не входят SQLite WAL/SHM/locks, FTS-индексы и прочие оперативные таблицы базы: это служебные данные, а не дополнительные сообщения. Их имена и исходное число строк перечислены в index.json. Raw state.db и ранний неполный transcripts.json в репозиторий не копируются. Закрытые изображения, эталоны, постраничные test-ответы и test-оценки здесь не публикуются.

## Индекс сессий

| Папка | Источник | Сообщений | Родитель | JSONL |
|---|---|---:|---|---|
| session-01 | oneshot | 2 | — | [part-001.jsonl](session-01/part-001.jsonl) |
| session-02 | oneshot | 1 | session-01 | [part-001.jsonl](session-02/part-001.jsonl) |
| session-03 | oneshot | 2 | session-02 | [part-001.jsonl](session-03/part-001.jsonl) |
| session-04 | oneshot | 2 | session-03 | [part-001.jsonl](session-04/part-001.jsonl) |
| session-05 | oneshot | 7 | session-04 | [part-001.jsonl](session-05/part-001.jsonl) |
| session-06 | oneshot | 44 | session-05 | [part-001.jsonl](session-06/part-001.jsonl) |
| session-07 | oneshot | 126 | — | [part-001.jsonl](session-07/part-001.jsonl) |
| session-08 | oneshot | 36 | session-07 | [part-001.jsonl](session-08/part-001.jsonl) |
| session-09 | oneshot | 43 | session-08 | [part-001.jsonl](session-09/part-001.jsonl) |
| session-10 | oneshot | 10 | session-09 | [part-001.jsonl](session-10/part-001.jsonl) |
| session-11 | subagent | 42 | session-10 | [part-001.jsonl](session-11/part-001.jsonl) |
| session-12 | oneshot | 7 | session-10 | [part-001.jsonl](session-12/part-001.jsonl) |
| session-13 | oneshot | 508 | session-12 | [part-001.jsonl](session-13/part-001.jsonl) |
| session-14 | subagent | 50 | session-13 | [part-001.jsonl](session-14/part-001.jsonl) |
| session-15 | subagent | 155 | session-13 | [part-001.jsonl](session-15/part-001.jsonl) |
| session-16 | subagent | 69 | session-13 | [part-001.jsonl](session-16/part-001.jsonl) |
| session-17 | subagent | 71 | session-13 | [part-001.jsonl](session-17/part-001.jsonl) |
| session-18 | subagent | 68 | session-13 | [part-001.jsonl](session-18/part-001.jsonl) |
| session-19 | subagent | 108 | session-13 | [part-001.jsonl](session-19/part-001.jsonl) |
| session-20 | subagent | 51 | session-13 | [part-001.jsonl](session-20/part-001.jsonl) |
| session-21 | subagent | 56 | session-13 | [part-001.jsonl](session-21/part-001.jsonl) |
| session-22 | subagent | 62 | session-13 | [part-001.jsonl](session-22/part-001.jsonl) |
| session-23 | subagent | 66 | session-13 | [part-001.jsonl](session-23/part-001.jsonl) |
| session-24 | subagent | 82 | session-13 | [part-001.jsonl](session-24/part-001.jsonl) |

## Проверки экспорта

Экспортированы исходники всех 15 зарегистрированных решений (238 файлов); для S02–S04 исходные ZIP сохранены отдельно с описанием исключённого байткода, 32 train/public записей измерений и 13 Markdown-файлов board. Все 1668 нативных сообщений представлены один раз; отсутствующих сессий и потерянных строк нет. Исходная операторская база и зарегистрированные пакеты не изменялись. Полный повторный запуск моделей при экспорте не выполнялся.
