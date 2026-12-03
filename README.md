# AR-03 — распознавание таблиц на изображениях

AR-03 восстанавливает структуру и текст таблиц по изображению страницы: границы таблиц, строки, столбцы, объединённые и пустые ячейки. Решатель S08 работает локально на CPU без LLM. Его алгоритм выбран в эволюционной кампании Arena и упакован в навык для Hermes Agent.

## Как устроено решение

```mermaid
flowchart LR
    A[Изображение страницы] --> B[DocLayout-YOLO: области таблиц]
    B --> C[SLANet_plus: структура и вырезки ячеек]
    C --> D[Исходные и расширенные вырезки; текстовые строки]
    D --> E[PP-OCRv6_tiny_rec: текст и уверенность]
    E --> F[Выбор OCR, восстановление сетки и координат]
    F --> G[JSON: таблицы и ячейки]
```

S08 восстанавливает корректную сетку и выбирает текст из четырёх вариантов OCR: исходная и расширенная вырезки ячейки, а для многострочного текста — чтение отдельных полос в каждой из них. Выбор учитывает уверенность OCR и длину текста. Веса трёх моделей фиксированы; эволюционируют геометрические эвристики и обработка структуры. [Алгоритм, параметры и ограничения](docs/solution.md).

## Результаты кампании main-01

| Решение | Train (100) | Public (100) | Private (200) |
|---|---:|---:|---:|
| Baseline | 0,804262 | 0,779644 | 0,761658 |
| **S08** | **0,838307** | **0,835311** | **0,819086** |
| Прирост, п.п. | +3,40 | +5,57 | **+5,74** |

Метрика — средний TEDS (Tree Edit Distance-based Similarity) по страницам (0–1, больше — лучше): учитывает сходство структуры и текста таблиц с эталоном. Train/public baseline соответствуют S01; private baseline измерен отдельно на тех же 200 страницах, что и финалисты. Прирост private — 7,54% относительно baseline; нулевые оценки включены.

![Сравнение baseline и финалистов на private](results/main-01/figures/private-comparison.svg)

Данные: PubTables-1M, официальное разделение по документам, seed 42. Поиск: 15 регистраций (включая S01), 5 финалистов, 1 победитель. Train — Warm (6 CPU, 6 ГиБ); public/private — Cold (2 CPU, 2 ГиБ на контейнер, 4 слота). Исследовательские агенты Hermes используют `deepseek-ai/DeepSeek-V4.1-Flash-1017`; распознавание и TEDS выполняются без LLM.

Улучшение на train и public подтвердилось на private. Число нулевых оценок на private сократилось с 9 до 1; F1 детекции немного снизился (0,987603 → 0,983402). Различия между близкими финалистами не проверялись на статистическую значимость.

[Данные](case/dataset/README.md) · [Условия кампании](case/campaign/campaign.md) · [Отчёт с диагностикой](results/main-01/RESULTS.md)

## Быстрый старт

Python 3.13 и uv. Все команды ниже выполняются из корня репозитория.

```bash
uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python -r case/dataset/requirements.txt -r case/metric/requirements.txt
.venv/bin/python -B skill/scripts/demo.py --check-saved
```

Проверка сохранённого демо не требует Docker, API-ключа или повторного OCR. Ожидаемый результат: `status: verified`, две задачи с 2 таблицами / 92 ячейками и 1 таблицей / 112 ячейками. Проверяются JSON, геометрия сетки и последовательность вызовов инструментов, но не точность текста по TEDS.

Проверки кода и метрики:

```bash
.venv/bin/python -B -m pytest case/tests skill/tests tests
uv run python -m evaluator.smoke
```

Для живого распознавания необходимы Docker и закреплённые веса. Для запуска через Hermes дополнительно нужен ключ LiteLLM в локальном `.env`. При подготовленных ресурсах:

```bash
export AR03_RESOURCES=/path/to/arena-ar03-operator
.venv/bin/python -B skill/scripts/recognize.py --image page.webp --output answer.json --resources "$AR03_RESOURCES"
.venv/bin/python -B skill/scripts/recognize.py --verify answer.json --source-image page.webp
```

[Установка и живое демо в Hermes](skill/tests/README.md) · [Инструкция навыка](skill/SKILL.md)

## Воспроизведение замеров

[REPRODUCE.md](case/REPRODUCE.md) описывает установку данных и моделей, подготовку и запуск независимой кампании. [Операторский справочник](case/deploy/OPERATIONS.md) содержит команды контрольного baseline, экспорта и остановки. Для повторного измерения нужен зафиксированный набор данных: оператор передаёт архив `ar03-operator-data-100-100-200-v2.tar.gz` закрытым способом. Он хранится вне Git, как и веса моделей. Установка производится локально через `bootstrap --dataset-archive`; если проверенные данные уже установлены, архив не нужен. Новая кампания может дать другие кандидаты из-за стохастического поиска. Полный повтор с чистой машины не подтверждён; общий набор тестов Arena имеет известные платформенные ограничения на macOS.

Контрольный прогон baseline на всех 200 private-страницах (только в подготовленном операторском окружении с работающими сервисами):

```bash
.venv/bin/python -B case/deploy/operatorctl.py reference --resources "$AR03_RESOURCES" --reference-split private --reference-mode cold --source-ref 'Контрольный замер baseline'
```

Новая эволюция и её финализация описаны в REPRODUCE; сохранённый отчёт при этом не заменяется. [Команды и статус проверок проекта](docs/publication-checks.md).

## Материалы проекта

| Материал | Содержание |
|---|---|
| [Отчёт](results/main-01/RESULTS.md), [CSV](results/main-01/results.csv), [JSON](results/main-01/results.json) | Все оценки, сравнение с baseline, ошибки и стоимость |
| [Кривая](results/main-01/figures/evolution.svg), [AUC](results/main-01/figures/auc.svg), [родословная](results/main-01/figures/lineage.svg) | Динамика поиска и связи кандидатов |
| [Журнал](results/main-01/history.json), [кандидаты](case/ways/README.md), [ревью и findings](results/main-01/board) | Гипотезы, мутации, оценки, исходники |
| [Трейсы](results/main-01/traces/README.md) | 24 сессии Hermes, 1668 сообщений |
| [Домен](docs/domain.md), [Arena](docs/arena.md), [эволюция](docs/evolution.md), [S08](docs/solution.md) | Методология и разбор алгоритма |
| [Демо](skill/tests/README.md), [сессии](results/demo/sessions.json), [сводка](results/demo/summary.json) | Вызов навыка и программная проверка |

## Структура репозитория

```text
arena/     движок Arena: оценщик, runner, протоколы, Hermes
case/      задача, датасет, метрика, кампания, baseline и S01–S15
skill/     SKILL.md, CLI решателя, демонстрация и тесты
results/   отчёт, замеры, графики, журнал, снимки и трейсы
docs/     домен, архитектура, эволюция, итоговое решение и ADR
```

В текущий пакет не входят закрытые входы, эталоны и постраничные public/private-результаты, секреты и локальные окружения. [Лицензия данных](case/dataset/LICENSE-PubTables-1M.txt) · [Лицензия TEDS](case/metric/LICENSE-TEDS.txt).
