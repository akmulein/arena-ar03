# Тесты навыка (минимум)

Две задачи для агента на естественном языке с программной проверкой:

| Задача | Проверка |
|---|---|
| «Распознай таблицы на странице PMC4967509_3. Сохрани структуру и текст ячеек в JSON и программно проверь результат. Сообщи, сколько таблиц и ячеек получилось.» | 2 таблицы, 92 ячейки, 84 непустые. `valid: true`. TEDS 0,866408 по официальному эталону. |
| «На странице PMC4608101_2 найди таблицы, восстанови строки, столбцы и объединённые ячейки с текстом. Сохрани JSON, проверь целостность сетки и границы таблиц. Дай ссылку на файл.» | 1 таблица, 112 ячеек, 112 непустых. `valid: true`. TEDS 0,859369 по официальному эталону. |

Hermes вызывает `skill_view → ar03_recognize → ar03_verify`. Верификация проверяет структуру JSON, покрытие сетки и геометрию. Точность текста измеряется отдельно по эталону. Сохранены [сессии Hermes](../../results/demo/sessions.json) и [результаты двух задач](../../results/demo/summary.json).

### Проверка сохранённых запусков Hermes

Из корня репозитория после [установки зависимостей](../../README.md#установка-и-проверки):

```bash
.venv/bin/python -B skill/scripts/demo.py --check-saved
```

Ожидается `status: verified`. Docker, LLM и OCR не запускаются. Для пересчёта качества этих двух ответов используются уже опубликованные эталоны:

```bash
.venv/bin/python -B skill/scripts/demo_metrics.py \
  --references results/demo/quality/references \
  --answers results/demo/answers --output "$(mktemp -d)/evaluation"
```

### Живое демо в Hermes

Нужен запущенный Docker, модели, Hermes и собственный ключ LiteLLM в локальном `.env` ([настройка](../../case/REPRODUCE.md#окружение-и-ключ)). Полный датасет кампании не нужен.

```bash
export AR03_RESOURCES="$(dirname "$PWD")/arena-ar03-operator"
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step models
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step images
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step researcher
OUT="$(mktemp -d)/hermes-demo"
"$AR03_RESOURCES/researcher-runtime/hermes/.venv/bin/python" -B skill/scripts/demo.py --resources "$AR03_RESOURCES" --output "$OUT"
.venv/bin/python -B skill/scripts/demo.py --check-saved --output "$OUT"
```

Агент получает доступ к навыку и двум инструментам распознавания и проверки. Shell, Docker socket, ключ и закрытые данные ему недоступны.

### Визуальная галерея S08 на девяти страницах

[Отчёт на GitHub](../../results/demo/gallery-extended/evaluation/report.md) содержит метрики каждой страницы, изображения, рамки ячеек и восстановленные таблицы с подсветкой отличий от эталона. Это прямой прогон S08 на CPU, не девять вызовов Hermes.

На девяти страницах TEDS = 0,820726, TEDS-Struct = 0,870644, Cell F1 = 0,338314, Numeric Accuracy = 0,647343. Найдены все 10 таблиц, ложных детекций нет. На PMC4460001_7 при правильной детекции TEDS составляет 0,125044: модель структуры предсказала 148 ячеек вместо 24. Это пример, почему оценка детекции отдельно недостаточна.

Все девять изображений и официальные эталоны PubTables-1M включены в `results/demo/gallery-extended/`. Первые пять страниц выбраны по характеристикам эталонов, ещё четыре — визуально по наличию рисунков и таблиц до запуска OCR. Документы кампании исключены. Ревизия источника и протокол выбора сохранены в `selection.json`. Лицензия — [CDLA-Permissive-2.0](../../case/dataset/LICENSE-PubTables-1M.txt). Это демонстрационный набор, не private кампании.

**Просмотр готовой визуализации** после клонирования:

```bash
open results/demo/gallery-extended/evaluation/report.html  # macOS
```

На Linux используйте `xdg-open`, на Windows — браузер. HTML и соседний каталог `figures/` работают офлайн. Зелёный обозначает совпадение диапазона и текста, жёлтый — ошибку текста, красный — лишний диапазон, серый — пропущенный. Объединения ячеек сохраняются при отображении. Цвета показывают точные совпадения по правилам Cell F1, а не операции TEDS.

**Полный повторный прогон девяти страниц** (новое распознавание, JSON, метрики и визуализация). Из корня клона с запущенным Docker:

```bash
uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python -r case/dataset/requirements.txt -r case/metric/requirements.txt
export AR03_RESOURCES="$(dirname "$PWD")/arena-ar03-operator"
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step models
.venv/bin/python -B case/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES" --step images
OUT="$(mktemp -d)/evaluation"
.venv/bin/python -B skill/scripts/demo_gallery.py run \
  --gallery results/demo/gallery-extended \
  --resources "$AR03_RESOURCES" --output "$OUT"
open "$OUT/report.html"  # macOS
```

**Пересчёт метрик и визуализации по сохранённым ответам** после установки зависимостей (без OCR, Docker, LLM или скачивания датасета):

```bash
OUT="$(mktemp -d)/evaluation"
.venv/bin/python -B skill/scripts/demo_gallery.py run \
  --gallery results/demo/gallery-extended \
  --answers results/demo/gallery-extended/evaluation/answers \
  --output "$OUT"
open "$OUT/report.html"  # macOS
```

В новом каталоге сохраняются предсказания, эталоны, метрики каждой страницы, `metrics.json`, `metrics.csv`, `report.md`, `report.html` и графики. Сопоставлять нужно метрики и хеши предсказаний. Режим и время выполнения могут отличаться. Полные архивы PubTables-1M и операторские манифесты нужны только для подбора новых примеров, не для этих команд.
