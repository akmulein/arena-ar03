# AR-03: навык распознавания таблиц, выращенный на арене

Тема: AR-03 — распознавание таблиц на изображениях страниц.

S08 находит таблицы, восстанавливает строки, столбцы и объединённые ячейки, распознаёт текст и возвращает структурированный JSON. Пайплайн DocLayout-YOLO → SLANet_plus → PP-OCRv6_tiny_rec работает локально на CPU без LLM. Эволюционный поиск оптимизирует геометрию вырезок и выбор результатов OCR.

[Оригинальная Arena](https://gitlab.deeppavlov.ai/deeppavlov/arena) — движок поиска и сравнения кандидатов. В проект включена её версия для проведения кампании AR-03. Hermes используется как агентный харнес, в том числе для вызова готового навыка.

## Итог в одной таблице

| | Train | Public | Private |
|---|---:|---:|---:|
| Baseline | 0,804262 | 0,779644 | 0,761658 |
| Выращенное решение (S08) | **0,838307** | **0,835311** | **0,819086** |

Метрика — средний TEDS по страницам (0–1, больше — лучше). Учитываются структура и текст таблиц. Размеры train/public/private: 100/100/200 страниц. Прирост на private — 5,74 п.п. (+7,54% относительно baseline).

Лимит и число зарегистрированных решений: 15, включая S01 (baseline). Public AUC без baseline: 11,569880 за 14 вариантов. Финалистов: 5. Победитель: S08.

[Отчёт кампании](results/main-01/RESULTS.md) (замеры, кривая и AUC, родословная, журнал и ссылки на трейсы).

[Визуальный отчёт на девяти страницах](results/demo/gallery-extended/evaluation/report.md) (исходные изображения, эталонные и восстановленные таблицы, подсветка ошибок, метрики). Четыре страницы содержат также рисунки или графики. Команды повторной оценки и открытия HTML приведены в разделе «Как воспроизвести».

## Структура

- [docs/domain.md](docs/domain.md) — задача и классические подходы.
- [docs/arena.md](docs/arena.md) — Arena, роли, протоколы и границы доступа.
- [docs/evolution.md](docs/evolution.md) — подробное описание S01–S15, разбор мутаций, тупиков и вклада компонентов.
- [docs/solution.md](docs/solution.md) — алгоритм S08 и характерные ошибки.
- [docs/adr/](docs/adr) — инженерные решения и альтернативы.
- [case/](case/README.md) — кейс, данные, метрика, кампания и baseline.
- [skill/](skill/SKILL.md) — навык, скрипты и тесты.
- results/ — результаты кампании и демонстраций.
- arena/ — движок Arena.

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

Последняя команда проверяет два сохранённых запуска Hermes без Docker, ключа или закрытого датасета.

### Запуск решения и навыка

Для прямого запуска S08 нужны Docker и веса моделей. API-ключ и данные кампании не нужны.

```bash
export AR03_RESOURCES="$(dirname "$PWD")/arena-ar03-operator"
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step models
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step images
.venv/bin/python -B skill/scripts/recognize.py --image skill/tests/inputs/PMC4967509_3.jpg --output /tmp/ar03-answer.json --resources "$AR03_RESOURCES"
.venv/bin/python -B skill/scripts/recognize.py --verify /tmp/ar03-answer.json --source-image skill/tests/inputs/PMC4967509_3.jpg
```

[Демо в Hermes и оценивание девяти страниц](skill/tests/README.md) — инструкции живого запуска агента, независимого прогона S08 и пересчёта метрик без OCR. Для Hermes необходим собственный ключ DeepPavlov LiteLLM.

Открыть готовый HTML-отчёт после клонирования (macOS):

```bash
open results/demo/gallery-extended/evaluation/report.html
```

На Linux используйте `xdg-open`. На Windows откройте файл в браузере. Отчёт работает офлайн вместе с каталогом `figures/`.

### Данные, кампания и замеры

[Инструкция воспроизведения кампании](case/REPRODUCE.md) содержит подготовку замороженных данных, запуск новой кампании, контрольный замер baseline и экспорт результатов. Закрытый операторский архив хранится вне репозитория. Для девяти демонстрационных страниц он не требуется.

Построение кривой, AUC и родословной из сохранённых оценок без запуска моделей:

```bash
.venv/bin/python -B case/plot_campaign.py
```

## Модели

| Роль | Модель / версия |
|---|---|
| Исследователи, оркестратор | `deepseek-ai/DeepSeek-V4.1-Flash-1017` (DeepPavlov LiteLLM) |
| Детекция таблиц | `juliozhao/DocLayout-YOLO-DocStructBench`, `8c3299a30b8ff29a1503c4431b035b93220f7b11` |
| Структура таблиц | `PaddlePaddle/SLANet_plus`, `bae6e5f8c3c4e7da0c0b7639fdf3228fe76184e2` |
| OCR | `PaddlePaddle/PP-OCRv6_tiny_rec`, `0736086f72f666350ebcdc0c3a504eeac89cdfad` |
| Оценщик | Программный TEDS, `ar03-baseline-teds-v1` |

Модели и веса фиксированы в течение кампании. Сведения о проверке исследовательской модели приведены в [условиях подготовки](case/campaign/preparation.md).
