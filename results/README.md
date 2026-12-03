# Результаты AR-03

| Материал | Содержание |
|---|---|
| [main-01/](main-01/README.md) | Завершённая кампания: 15 кандидатов, 5 финалистов, победитель S08 |
| [Отчёт](main-01/RESULTS.md), [CSV](main-01/results.csv), [JSON](main-01/results.json) | Train/public/private, baseline, диагностика и затраты |
| [История](main-01/history.json), [трейсы](main-01/traces/README.md), [снимки](main-01/snapshots/README.md) | Регистрации, родословная и вызовы инструментов |
| [demo/](demo), [сессии](demo/sessions.json), [сводка](demo/summary.json) | Две задачи агенту, ответы S08 и программные проверки |
| [demo-attempts/](demo-attempts) | Технические сбои демо, не относящиеся к бюджету кампании |

S08: private TEDS **0,819086** против **0,761658** у baseline (+5,74 п.п.). Итоговые агрегаты раскрыты после финализации; текущий пакет не включает закрытые изображения, эталоны и постраничные public/private-оценки. Демо использует другие документы PubTables-1M и не измеряет TEDS.

[Команды проверки демо](../skill/tests/README.md) · [Воспроизведение эксперимента](../case/REPRODUCE.md)
