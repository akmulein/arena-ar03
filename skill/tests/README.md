# Тесты навыка (минимум)

Две задачи для агента на естественном языке с программной проверкой результата:

| Задача | Проверка |
|---|---|
| «Распознай таблицы на странице PMC4967509_3. Сохрани структуру и текст ячеек в JSON и программно проверь результат. Сообщи, сколько таблиц и ячеек получилось.» ([изображение](inputs/PMC4967509_3.jpg)) | 2 таблицы, 92 ячейки, 84 непустые; `valid: true`. [JSON](../../results/demo/answers/PMC4967509_3.json), [проверка](../../results/demo/checks/PMC4967509_3.json). |
| «На странице PMC4608101_2 найди таблицы, восстанови строки, столбцы и объединённые ячейки с текстом. Сохрани JSON, проверь целостность сетки и границы таблиц. Дай ссылку на файл.» ([изображение](inputs/PMC4608101_2.jpg)) | 1 таблица, 112 ячеек, 112 непустых; `valid: true`. [JSON](../../results/demo/answers/PMC4608101_2.json), [проверка](../../results/demo/checks/PMC4608101_2.json). |

[Точные задания](tasks.json) · [Происхождение изображений](image-provenance.json) · [Сессии Hermes](../../results/demo/sessions.json) · [Сводка](../../results/demo/summary.json).

Проверяются целостность сетки, диапазоны ячеек, текстовые поля и границы относительно изображения. `valid: true` подтверждает структуру результата, но не точность OCR; эталонов этих двух страниц нет, TEDS не измерялся. Страницы не входят в splits кампании.

Запуск: [Hermes Agent](https://github.com/NousResearch/hermes-agent) (`86fa9e6ca1de7ee71132d2be0103f3e37d1fa872`) + [навык ar03-tables](../SKILL.md). Последовательность инструментов: `skill_view → ar03_recognize → ar03_verify`. S08 выполняет распознавание в Cold DockerRunner на CPU.

### Проверка сохранённых результатов

```bash
uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python -r case/dataset/requirements.txt -r case/metric/requirements.txt
.venv/bin/python -B skill/scripts/demo.py --check-saved
```

Ожидается `status: verified`. Docker, LLM и новый OCR не используются.

### Живое демо в Hermes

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
