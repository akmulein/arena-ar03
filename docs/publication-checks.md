# Проверки публикации AR-03

## Проверка готового решения

Из корня репозитория:

```sh
uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python -r case/dataset/requirements.txt -r case/metric/requirements.txt
.venv/bin/python -B skill/scripts/demo.py --check-saved
.venv/bin/python -B -m pytest case/tests skill/tests tests
uv run --frozen ruff check .
.venv/bin/python -B -m evaluator.smoke
```

Сохранённое демо должно вернуть `status: verified`, 2 таблицы / 92 ячейки и 1 таблицу / 112 ячеек. Это проверка структуры и трассировки, не новое измерение TEDS. Полная кампания и private повторно не запускаются. Для общей проверки Arena используются `uv run --frozen pytest` и `uv run --frozen pyright`; в предыдущих запусках на macOS зафиксированы платформенные и инфраструктурные ошибки. Актуальный статус определяется фактическим запуском тестов, а не историческим числом passed.

## Результат проверки пакета

На Linux/Python 3.13 с доступными локальными зависимостями: **319 passed, 5 skipped** для `case/tests skill/tests tests`; сохранённое демо — `verified`; `evaluator.smoke` — passed. Docker-проверки не запускались. Это проверка без моделей и новых измерений, не подтверждение чистой установки строго по lock-файлу; Ruff/Pyright необходимо проверить в целевом окружении.

## Граница публикации

В текущий пакет публикации входят код, замороженные описания данных, агрегированные оценки, графики, журнал, очищенные трейсы и две отдельные страницы демо. Закрытые данные кампании, постраничные public/private результаты, `.env`, ключи, веса, окружения и операторский архив не входят в текущий пакет. Полный набор передаётся оператору закрытым способом; [инструкция](../case/REPRODUCE.md).

Перед коммитом проверьте `git status --short`, состав индекса (`git diff --cached --name-status`) и `git diff --cached --check`. Проверяйте также GitHub Releases: удаление ссылки из документации не удаляет ранее загруженный asset. Не публикуйте ZIP всей рабочей папки; для дистрибутива используйте `git archive` после фиксации проверенного коммита.

## Материалы

- [Итоговый отчёт](../results/main-01/RESULTS.md), [история](../results/main-01/history.json), [трейсы](../results/main-01/traces/index.json).
- [Методика повторного эксперимента](../case/REPRODUCE.md), [демо](../skill/tests/README.md).
