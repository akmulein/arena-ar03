# Демонстрация навыка AR-03 в Hermes

[Hermes Agent](https://github.com/NousResearch/hermes-agent), ревизия `86fa9e6ca1de7ee71132d2be0103f3e37d1fa872`, запускает [навык ar03-tables](../SKILL.md). LLM управляет инструментами; неизменённый S08 выполняет распознавание локально в Cold DockerRunner.

```mermaid
sequenceDiagram
    actor U as Пользователь
    participant H as Hermes
    participant S as Навык ar03-tables
    participant R as S08 / DockerRunner
    participant V as Валидатор
    U->>H: Запрос на естественном языке
    H->>S: skill_view
    S-->>H: Инструкция SKILL.md
    H->>R: ar03_recognize(image_id)
    R-->>H: JSON и сводка
    H->>V: ar03_verify(image_id)
    V-->>H: Проверка сетки и границ
    H-->>U: Путь к JSON и результат проверки
```

## Задачи и результаты

Точные запросы: [tasks.json](tasks.json). Входы — две официальные test-страницы PubTables-1M, документы которых не входят в splits кампании. [Происхождение изображений](image-provenance.json).

| Вход | Таблиц | Ячеек | Непустых | Cold, с | Результат |
|---|---:|---:|---:|---:|---|
| [PMC4967509_3](inputs/PMC4967509_3.jpg) | 2 | 92 | 84 | 11,39 | [JSON](../../results/demo/answers/PMC4967509_3.json), [проверка](../../results/demo/checks/PMC4967509_3.json) |
| [PMC4608101_2](inputs/PMC4608101_2.jpg) | 1 | 112 | 112 | 11,27 | [JSON](../../results/demo/answers/PMC4608101_2.json), [проверка](../../results/demo/checks/PMC4608101_2.json) |

Время — `DockerRunner.wall_seconds` с холодным запуском, CPU 2, RAM 2 ГиБ, сеть отключена. [Полные сессии](../../results/demo/sessions.json) содержат 16 native-сообщений с реальными tool calls. [Сводка](../../results/demo/summary.json).

Валидатор проверяет положительные размеры, диапазоны объединённых ячеек, строковые тексты, покрытие сетки без пересечений, наличие таблиц и границы относительно изображения. `valid: true` не гарантирует точность OCR: эталоны этих страниц не загружались, TEDS не измерялся.

## Проверить сохранённое демо

Из корня проекта:

```bash
uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python -r case/dataset/requirements.txt -r case/metric/requirements.txt
.venv/bin/python -B skill/scripts/demo.py --check-saved
```

Ожидается `status: verified` и 2/92, 1/112 таблиц/ячеек. Проверяются сохранённые JSON, исходные картинки, результаты и порядок вызовов `skill_view → ar03_recognize → ar03_verify`. Docker, LLM и новый OCR не используются.

## Запустить живое демо

Нужны Docker, подготовленные модели и Hermes, ключ LiteLLM в локальном `.env` ([настройка](../../case/REPRODUCE.md#окружение-и-ключ)). Полный датасет кампании не нужен. После установки Python-зависимостей подготовьте отдельный каталог ресурсов:

```bash
export AR03_RESOURCES=/path/to/arena-ar03-operator
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step models
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step images
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step researcher
```

Запуск для подготовленных ресурсов:

```bash
"$AR03_RESOURCES/researcher-runtime/hermes/.venv/bin/python" -B skill/scripts/demo.py --resources "$AR03_RESOURCES" --output /tmp/ar03-live-demo-01
.venv/bin/python -B skill/scripts/demo.py --check-saved --output /tmp/ar03-live-demo-01
```

Для каждого запуска используйте новый выходной каталог. Агенту доступны только чтение навыка и два инструмента с разрешёнными ID страниц; shell, ключ, Docker socket и закрытые данные недоступны. Кампания Arena не запускается повторно.

При наличии открытого эталона CLI `recognize.py --verify answer.json --reference reference.json` дополнительно рассчитывает TEDS. [Учёт токенов](../../results/demo/llm-usage.json) (36 431 — нижняя граница; [ограничение](../../results/demo/accounting-note.json)) и [технические попытки](../../results/demo-attempts) хранятся отдельно от кампании.
