# AR-03: распознавание таблиц на CPU

Задача — получить JSON/HTML таблиц со строками, столбцами, объединениями и текстом ячеек по изображению страницы. Текущий baseline: DocLayout-YOLO → SLANet_plus → PP-OCRv6_tiny_rec. Код находится в `ways/baseline`, веса доступны только runner через read-only `/assets/models`. Модели кэшируются в процессе, CPU использует 6 потоков в Warm и 2 в Cold согласно квоте контейнера, OCR обрабатывает до восьми ячеек за батч. Предобработка включает выравнивание и bilateral-фильтр перед OCR.

Основная метрика — mean(page TEDS), maximize, [0,1], пакет `ar03-baseline-teds-v1`. TEDS-struct, detection precision/recall/F1, numeric accuracy и Cell F1 используются для диагностики. Решатель и метрика работают без LLM: `uses_model=False`.

| Параметр основной кампании | Значение |
|---|---|
| Предложения | 15 зарегистрированных версий, включая неудачные |
| Train | 100 страниц, Warm, полная обратная связь |
| Public | 100 страниц, Cold, только агрегированный score |
| Test/private | 200 страниц, Cold, только статус исследователям |
| Финалисты / итог | K=5 / N=1 |

Датасет — PubTables-1M с официальным разделением по документам: train → train, validation → public, test → private. Активные списки зафиксированы с seed 42: 100 train, 100 public, 200 test; документов соответственно 100/100/199, пересечений между splits нет. Балансировка и лимит страниц документа не используются. Профиль `ar03-geometry-lossless-v2`: поворот ±2°, масштаб 0.825–1.0, без добавленных шума, размытия и JPEG-сжатия, результат — lossless WebP. Исходные JPEG могут содержать собственные артефакты.

Для новой установки используется отдельный GitHub Release с архивом `ar03-data-100-100-200-v2.tar.gz` размером около 143 МБ. Он содержит только выбранные 400 страниц: готовые изображения и эталоны, frozen manifests, выбранные исходные JPEG и native annotations, provenance и лицензию CDLA-Permissive-2.0. Полные исходные архивы не скачиваются. Данные устанавливаются вне Git, а researcher видит только активный train и read-only код метрики. Автор проекта должен опубликовать asset отдельным release-шагом из [OPERATIONS](deploy/OPERATIONS.md#публикация-компактного-набора-автором-проекта).

Dataset ID — `ar03-fixed-100-100-200-ar03-geometry-lossless-v2`. Conditions ID учитывает архитектуру CPU, размеры выборок, версию данных и Warm/Cold; точное значение находится в операторском `config.json` и API. Зафиксированные manifests, aggregate metadata и происхождение — в `dataset/manifest.json`, `selection.json`, `audit-record.json` и `provenance.json`.

Исследовательские роли используют штатные Arena/Hermes и `deepseek-ai/DeepSeek-V4.1-Flash-1017` через DeepPavlov LiteLLM. LLM работает удалённо, распознавание и TEDS — локально в Docker. История исследований и вызовов инструментов сохраняется автоматически в операторском native Hermes SessionDB. Обязательное правило независимости страниц и разрешённые изменения — в [RESEARCH.md](RESEARCH.md) и [campaign.md](campaigns/main-01/campaign.md).

Сеть runner выключена. Public/private входы, эталоны, журналы и артефакты, Docker socket и операторские ключи недоступны исследователям. Метрика читается, но оценщик использует защищённую неизменяемую копию. Полная проверка инфраструктуры выполняется перед оцениванием кандидата; между страницами проверяется отзыв допуска.

Начните с [корневого README](../../README.md): clone → окружение → `.env` → bootstrap → prepare → run → export. Подробные команды, release-asset, прогресс, графики и транскрипты описаны в [OPERATIONS](deploy/OPERATIONS.md). Единственная кампания — [main-01](campaigns/main-01/campaign.md).

Автотесты используют синтетические данные и подмены моделей. Docker-проверки включаются явно через `AR03_RUN_DOCKER_TESTS=1`, модельный smoke — дополнительно через `AR03_RUN_MODEL_SMOKE=1`; обычный pytest реальных моделей не запускает.
