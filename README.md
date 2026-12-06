# AR-03: навык распознавания таблиц, выращенный на арене

Тема: AR-03 — распознавание таблиц на изображениях страниц.

Решение S08 восстанавливает границы таблиц, строки, столбцы, объединённые ячейки и текст. DocLayout-YOLO → SLANet_plus → PP-OCRv6_tiny_rec; структура и OCR уточняются геометрическими эвристиками. Решатель работает локально на CPU без LLM. [Алгоритм](docs/solution.md) упакован в [навык Hermes](skill/SKILL.md).

## Итог в одной таблице

| | Train | Public | Private |
|---|---:|---:|---:|
| Baseline | 0,804262 | 0,779644 | 0,761658 |
| Выращенное решение (S08) | **0,838307** | **0,835311** | **0,819086** |

Метрика — средний TEDS по страницам (0–1, больше — лучше), учитывающий структуру и текст таблиц. Train/public/private: 100/100/200 страниц. Baseline на train/public соответствует S01; на private baseline и финалисты измерены на одинаковых 200 страницах. Прирост S08 на private — 5,74 п.п. (+7,54% относительно baseline).

Лимит предложенных решений: 15. Кандидатов в журнале: 15 (включая S01 — копию baseline). AUC кривой public best-so-far: 12,349523 (15 регистраций); без S01 — 11,569880 (14 регистраций). Финалистов: 5; победитель: S08.

[Отчёт](results/main-01/RESULTS.md) · [CSV](results/main-01/results.csv) · [JSON](results/main-01/results.json) · [Журнал](results/main-01/history.json) · [Кривая](results/main-01/figures/evolution.svg) · [AUC](results/main-01/figures/auc.svg) · [Родословная](results/main-01/figures/lineage.svg) · [Трейсы](results/main-01/traces/index.json)

Трейсы: 24 сессии Hermes, 1668 сообщений в JSONL-shards; [индекс](results/main-01/traces/index.json) связывает сессии, родительские ID и файлы. [Системные промпты](results/main-01/traces/system-prompts.json) и [учёт LLM](results/main-01/traces/model-usage.json) сохранены отдельно. [Исходные ZIP S02–S04](results/main-01/snapshots) не перепаковывались: восемь файлов `.pyc` исключены только из читаемых исходников (2/3/3 соответственно).

![Сравнение baseline и финалистов на private](results/main-01/figures/private-comparison.svg)

## Структура

- [docs/domain.md](docs/domain.md) — обзор домена и классических подходов.
- [docs/arena.md](docs/arena.md) — устройство арены, протоколы и изоляция.
- [docs/evolution.md](docs/evolution.md) — кривая, родословная, мутации, анализ обобщения.
- [docs/solution.md](docs/solution.md) — итоговое решение S08, алгоритм и ограничения.
- [docs/talk.md](docs/talk.md) — план рассказа.
- [docs/adr/](docs/adr) — архитектурные решения и условия эксперимента.
- [case/](case/README.md) — кейс арены: задача, данные, метрика, кампания, baseline и кандидаты.
- [skill/](skill/SKILL.md) — итоговый навык, [CLI](skill/scripts/README.md) и [тесты](skill/tests/README.md).
- [results/](results) — [отчёт кампании](results/main-01/RESULTS.md), журнал, замеры, графики, [демо Hermes](results/demo/summary.json) и [технические попытки демо](results/demo-attempts).
- [arena/](arena) — движок Arena, включённый в репозиторий.

## Как воспроизвести

### Установка и проверки

```bash
git clone https://github.com/akmulein/arena-ar03.git
cd arena-ar03
uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python -r case/dataset/requirements.txt -r case/metric/requirements.txt
.venv/bin/python -B -m pytest case/tests skill/tests tests
uv run --frozen ruff check .
.venv/bin/python -B -m evaluator.smoke
.venv/bin/python -B skill/scripts/demo.py --check-saved
```

Arena уже включена в репозиторий. Проверки метрики находятся в `case/tests/test_metric.py` и `case/tests/test_metric_visibility.py`. Проверка сохранённого демо не требует Docker, ключа или датасета. [Описание проверок](docs/publication-checks.md).

### Запуск решения и навыка

Требуются Docker и веса моделей. Для прямого запуска S08 API-ключ и датасет кампании не нужны.

```bash
export AR03_RESOURCES="$(dirname "$PWD")/arena-ar03-operator"
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step models
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step images
.venv/bin/python -B skill/scripts/recognize.py --image skill/tests/inputs/PMC4967509_3.jpg --output /tmp/ar03-answer.json --resources "$AR03_RESOURCES"
.venv/bin/python -B skill/scripts/recognize.py --verify /tmp/ar03-answer.json --source-image skill/tests/inputs/PMC4967509_3.jpg
```

[Живое демо в Hermes](skill/tests/README.md) — две задачи на естественном языке, вызов навыка и программная проверка. Для агента необходим собственный ключ DeepPavlov LiteLLM.

### Данные, кампания и замеры

Точный состав замороженных выборок хранится у оператора. [Подготовка данных](case/dataset/README.md) описывает источник, seed, преобразования и контрольные суммы. Закрытый архив не публикуется; для повторной оценки оператор устанавливает его вне репозитория. Используйте отдельный каталог ресурсов для нового эксперимента.

```bash
export AR03_RESOURCES="$(dirname "$PWD")/arena-ar03-reproduction"
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --dataset-archive /private/path/ar03-operator-data-100-100-200-v2.tar.gz
.venv/bin/python -B case/deploy/operatorctl.py prepare --resources "$AR03_RESOURCES" --mode main --max-solutions 15 --finalists 5 --output-count 1 --closed-source "$AR03_RESOURCES/data"
.venv/bin/python -B case/deploy/operatorctl.py run --resources "$AR03_RESOURCES" --source-ref 'Независимая кампания AR-03'
```

Перед запуском настройте локальный `.env` согласно [REPRODUCE.md](case/REPRODUCE.md). Подготовка и поиск используют [prompts/prepare.md](arena/prompts/prepare.md), [prompts/start.md](arena/prompts/start.md) и [условия кейса](case/campaign/campaign.md). По завершении отдельной кампании экспорт журнала, кривой и родословной:

```bash
.venv/bin/python -B case/deploy/operatorctl.py export --resources "$AR03_RESOURCES" --output case/publications/reproduction
```

Контрольный замер baseline на private (после финализации, в подготовленном операторском окружении):

```bash
.venv/bin/python -B case/deploy/operatorctl.py reference --resources "$AR03_RESOURCES" --reference-split private --reference-mode cold --reference-name template-check --source-ref 'Контрольный замер baseline'
```

[Полная инструкция](case/REPRODUCE.md) · [Операторские команды](case/deploy/OPERATIONS.md). Train — Warm (6 CPU / 6 ГиБ); public/private — Cold (2 CPU / 2 ГиБ на контейнер, 4 слота). Повторная эволюция стохастична и не обязана дать S08. Сохранённые замеры не перезаписываются; полный повтор с чистой машины не подтверждён.

## Модели

| Роль | Модель / версия |
|---|---|
| Исследователи, оркестратор | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, DeepPavlov LiteLLM |
| Детекция таблиц | `juliozhao/DocLayout-YOLO-DocStructBench`, `8c3299a30b8ff29a1503c4431b035b93220f7b11` |
| Структура таблиц | `PaddlePaddle/SLANet_plus`, `bae6e5f8c3c4e7da0c0b7639fdf3228fe76184e2` |
| OCR | `PaddlePaddle/PP-OCRv6_tiny_rec`, `0736086f72f666350ebcdc0c3a504eeac89cdfad` |
| Оценщик | Программный TEDS, `ar03-baseline-teds-v1`, без LLM |

Дата проверки исследовательской модели: 1 декабря 2026 года. AA Intelligence Index для точной версии модели не зафиксирован в материалах кампании. Веса решателя закреплены в [bootstrap.py](case/deploy/bootstrap.py), обучение и замена весов в поиске не выполнялись. [Версии и подготовка](case/campaign/preparation.md).
