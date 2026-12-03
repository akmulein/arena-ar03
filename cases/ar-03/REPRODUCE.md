# Необязательное воспроизведение AR-03

Готовый проект проверяется без запуска: [результаты](campaigns/main-01/RESULTS.md), [код S08](ways/S08), [история](campaigns/main-01/history.json) и [трейсы](campaigns/main-01/traces/README.md) уже находятся в репозитории. Команды ниже нужны только для нового самостоятельного эксперимента. Они скачивают данные и веса, используют локальный CPU и расходуют токены исследовательской LLM. Внешняя операторская папка при просмотре готового проекта не нужна.

Для защиты есть отдельная [демонстрация готового навыка в Hermes](demo/README.md): две страницы вне выборок кампании, задания на естественном языке, настоящие tool calls и проверка результатов. Её сохранённые файлы проверяются без новых модельных запросов; живой показ не требует запуска эволюции или установки датасета кампании.

## Окружение и ключ

Нужны Git, uv, Python 3.13 и Docker Desktop. Для профиля MacBook Air M5 с 16 ГБ RAM выделите Docker не меньше 8 CPU и 10 ГиБ RAM, подключите питание и предусмотрите 10–15 ГБ свободного диска. Воспроизведение AMD64 с реальными моделями отдельно не проверялось.

Все последующие команды выполняются из корня клона:

```sh
git clone https://github.com/akmulein/arena-ar03.git
cd arena-ar03
export AR03_RESOURCES="$(dirname "$PWD")/arena-ar03-operator"

uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python -r cases/ar-03/dataset/requirements.txt -r cases/ar-03/metric/requirements.txt

cp -n .env.example .env
chmod 600 .env
nano .env
```

В локальном `.env` задайте ключ собственного аккаунта DeepPavlov LiteLLM, без префикса `Bearer`:

```dotenv
AR03_LLM_API_KEY="ВАШ_КЛЮЧ"
```

Файл игнорируется Git и читается автоматически. Доступна модель `deepseek-ai/DeepSeek-V4.1-Flash-1017`, OpenAI-совместимый адрес сервиса — `https://litellm-backend.deeppavlov.ai/v1`. Ключ получает доверенный LLM-клиент; shell исследователей и runner его не получают. Для просмотра и анализа сохранённых результатов ключ не нужен.

## Данные и подготовка новой кампании

Нужен release-asset `ar03-data-100-100-200-v2.tar.gz` в GitHub Release `ar03-dataset-v2`. Это зафиксированные 400 страниц, около 143 МБ; полные архивы PubTables-1M не скачиваются. Если asset отсутствует у выбранного GitHub origin, используйте своё зеркало через `--dataset-url` или заранее полученный архив через `--dataset-archive`. Публикация asset — отдельный шаг автора, описанный в [OPERATIONS](deploy/OPERATIONS.md#публикация-компактного-набора-автором-проекта).

```sh
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES"
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py prepare --resources "$AR03_RESOURCES" --mode main --max-solutions 15 --finalists 5 --output-count 1 --closed-source "$AR03_RESOURCES/data"
```

Эти команды устанавливают фиксированные данные, веса и runtime и создают пустой операторский журнал. Они не запускают исследовательскую LLM и не оценивают кандидатов. Используйте новую папку ресурсов для независимого эксперимента; `prepare` запрещён поверх уже подготовленной кампании. Готовые результаты репозитория, S01–S15, board и трейсы завершённого поиска в новый исследовательский workspace не копируются.

## Проверка подключения и поиск

Необязательный `llm-check` делает два коротких платных синтетических запроса с tool calling, без изображений:

```sh
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py llm-check --resources "$AR03_RESOURCES"
```

По отдельному решению оператора запустите эволюцию. На macOS `caffeinate` предотвращает автоматический сон:

```sh
caffeinate -i .venv/bin/python -B cases/ar-03/deploy/operatorctl.py run --resources "$AR03_RESOURCES" --source-ref 'Запуск независимой кампании AR-03 владельцем'
```

На Linux опустите `caffeinate -i`. Train использует Warm: один контейнер на оценивание кандидата, 6 CPU / 6 потоков / 6 ГиБ. Public и private используют Cold: контейнер на страницу, четыре общих слота по 2 CPU / 2 потока / 2 ГиБ. Модели решателя исполняются локально, исследовательская LLM — удалённо. Прогресс выводится автоматически; исследователь получает подробный train, общий public score и только private-статус.

До финализации повторный `run` с тем же каталогом ресурсов продолжает прежний журнал и историю. После финализации кампанию нельзя начинать заново или сбрасывать её бюджет. Новая стохастическая кампания может предложить другие гипотезы и дать другие результаты; воспроизводятся данные, версии и процедура, а не побитовая последовательность ответов LLM.

## Проверки, результаты и завершение

```sh
uv run ruff check .
uv run pyright
uv run pytest
.venv/bin/python -B -m pytest cases/ar-03/tests
uv run python -m evaluator.smoke
```

Обычные проверки используют синтетические данные. Docker-тесты включаются явно через `AR03_RUN_DOCKER_TESTS=1`, модельный smoke — дополнительно через `AR03_RUN_MODEL_SMOKE=1`. Тесты AR-03, Ruff и smoke проходят; общий pytest не полностью зелёный на macOS, pyright отмечает отсутствие `os.waitid` в платформенном тесте. Подробности и числа — в [отчёте разработки](../../archive/development/ar03-final-submission-20261203.md).

Итоговые операторские данные нового эксперимента сохраняются под `$AR03_RESOURCES/runs/main-01/private`, журнал — под `search`. После финализации можно получить дополнительный безопасный train/public экспорт в новый каталог:

```sh
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py export --resources "$AR03_RESOURCES" --output cases/ar-03/campaigns/main-01/publication
```

Эта необязательная команда нужна автору нового запуска; для просмотра уже сданной кампании она не требуется. Завершив работу, остановите собственную инфраструктуру:

```sh
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py services-down --resources "$AR03_RESOURCES"
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py containers-down --resources "$AR03_RESOURCES"
```

Сервисные данные и результаты при остановке сохраняются. Дополнительные команды baseline, VPN, исходные данные и публикация release-asset описаны в [операторском справочнике](deploy/OPERATIONS.md).
