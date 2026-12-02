# AR-03: воспроизводимый запуск эволюции

AR-03 восстанавливает структуру и текст таблиц на сканах. Baseline: DocLayout-YOLO → SLANet_plus → PP-OCRv6_tiny_rec. Решатель работает на локальном CPU, основная метрика — программный TEDS. Исследовательские агенты Arena/Hermes используют внешнюю модель `deepseek-ai/DeepSeek-V4.1-Flash-1017` через DeepPavlov LiteLLM; Codex CLI и ChatGPT OAuth не нужны.

| Условие | Значение |
|---|---|
| Лимит решений | 15, включая неудачные версии |
| Train | 100 страниц, Warm: один контейнер на оценивание кандидата |
| Public | 100 страниц, Cold: контейнер на страницу, агенту только общий score |
| Test/private | 200 страниц, Cold: закрытая финальная проверка |
| Финальный отбор | K=5 финалистов, N=1 итоговое решение |

В Git находятся код, инструкции, зафиксированные рецепты и разрешённые aggregate metadata. Данные скачиваются отдельным архивом **≈143 МБ**, веса моделей — отдельно при bootstrap. Полные архивы PubTables-1M на десятки гигабайт не нужны. Данные, веса, ключи, журналы и полные транскрипты хранятся во внешнем операторском каталоге.

## Что установить

Нужны Git, [uv](https://docs.astral.sh/uv/) и запущенный Docker Desktop. Команды рассчитаны на Bash/Zsh: macOS ARM64/Intel, Linux с Docker Desktop, Windows через WSL2 с интеграцией Docker Desktop. Отдельный профиль обычного Docker Engine на Linux не проверен. Выделите Docker минимум 8 CPU и 10 ГиБ RAM; требуется 10–15 ГБ свободного места под образы, окружения и веса.

YOLO, SLANet, OCR и TEDS нагружают ваш компьютер. Train Warm использует один контейнер: 6 CPU, 6 потоков моделей и лимит памяти 6 ГиБ. Public/test Cold используют штатные 4 параллельных слота Arena: по 2 CPU, 2 потока и 2 ГиБ на контейнер; суммарный лимит runner — 8 ГиБ. Профиль рассчитан на MacBook Air M5 с 10 CPU и 16 ГБ RAM. DeepSeek выполняется удалённо. Оставьте питание подключённым и отключите автоматический сон на время кампании. Полная AMD64-сборка с реальным ML-инференсом пока не проверена; результаты разных архитектур не следует считать побитово одинаковыми.

## Клонирование и ключ

Замените `OWNER/REPO` на адрес GitHub-репозитория проекта. Приведённые команды предназначены для новой установки:

```sh
git clone https://github.com/OWNER/REPO.git arena-ar03
cd arena-ar03
export AR03_RESOURCES="$(dirname "$PWD")/arena-ar03-operator"

uv sync --frozen --python 3.13
uv pip install --python .venv/bin/python -r cases/ar-03/dataset/requirements.txt -r cases/ar-03/metric/requirements.txt

cp -n .env.example .env
chmod 600 .env
nano .env
```

В `.env` должна быть одна строка с полным ключом LiteLLM, выданным вам, без слова `Bearer`:

```dotenv
AR03_LLM_API_KEY="ВСТАВЬТЕ_ПОЛНЫЙ_КЛЮЧ"
```

Файл читается автоматически: `source` и `export` ключа не нужны. `.env` исключён из Git, Docker context и исследовательского workspace. Ключ получает только доверенный процесс LLM-запросов; shell исследователей и runner его не получают.

## Данные и подготовка

Для автоматического скачивания автор проекта должен заранее прикрепить `ar03-data-100-100-200-v2.tar.gz` к GitHub Release с тегом **`ar03-dataset-v2`**. `bootstrap` строит URL по `remote.origin.url`. Без опубликованного asset скачивание вернёт 404; альтернативы — `--dataset-url` или `--dataset-archive`. [Инструкция автору по выпуску набора](cases/ar-03/deploy/OPERATIONS.md#публикация-компактного-набора-автором-проекта).

```sh
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py bootstrap --resources "$AR03_RESOURCES"
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py prepare --resources "$AR03_RESOURCES" --mode main --max-solutions 15 --finalists 5 --output-count 1 --closed-source "$AR03_RESOURCES/data"
```

`bootstrap` устанавливает зафиксированные 400 страниц, веса, локальные Docker-образы и закреплённый runtime Hermes. `prepare` создаёт новую кампанию `main-01` и пустой журнал. Эти команды не запускают эволюцию, не вызывают исследовательскую LLM и не оценивают модели. Готовые данные не заменяются; `prepare` нельзя повторять поверх уже подготовленной кампании.

## Проверка и запуск

Необязательная проверка подключения делает **два коротких платных LLM-запроса** с синтетическим tool calling, без изображений и кандидатов:

```sh
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py llm-check --resources "$AR03_RESOURCES"
```

Когда готовы начать расходовать бюджет кампании и LLM, запустите самостоятельно:

```sh
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py run --resources "$AR03_RESOURCES" --source-ref 'Запуск основной кампании AR-03 владельцем проекта'
```

`run` включает инфраструктуру, выполняет проверку изоляции и допуска, затем запускает штатный эволюционный цикл Arena. Прогресс по решениям и страницам показывается автоматически каждые пять секунд. Повторная команда `run` продолжает прежний журнал и сохранённую историю Hermes; заново выполнять `prepare` не нужно.

## Результаты

В отдельном терминале можно смотреть `progress --watch` или получить снимок `progress --json`. Графики и CSV автоматически сохраняются в `$AR03_RESOURCES/runs/main-01/private/progress/{train,public}`. Там есть реальные score, регрессии, родословная и штатная public AUC по порядку всех зарегистрированных решений, без baseline.

После финализации или явной остановки кампании и завершения принятых оцениваний:

```sh
.venv/bin/python -B cases/ar-03/deploy/operatorctl.py export --resources "$AR03_RESOURCES" --output cases/ar-03/campaigns/main-01/publication
```

Этот экспорт содержит разрешённую историю, версии решений и графики train/public. Закрытые test-результаты, ключи и полные LLM-транскрипты остаются у оператора. Они не публикуются в GitHub вместе с результатами.

Подробности установки, альтернативной загрузки, прогресса, транскриптов, финальных результатов и возобновления — в [OPERATIONS](cases/ar-03/deploy/OPERATIONS.md). Постановка и параметры — в [описании кейса](cases/ar-03/README.md) и [условиях кампании](cases/ar-03/campaigns/main-01/campaign.md). Воспроизводятся данные, версии и процедура; стохастический поиск LLM может предложить другие идеи и получить другие результаты.

Исходное ядро — [Arena DeepPavlov](https://gitlab.deeppavlov.ai/deeppavlov/arena/-/commits/main); происхождение импорта и baseline записано в [provenance.json](cases/ar-03/provenance.json). Источник данных — PubTables-1M; условия распространения включены в [CDLA-Permissive-2.0](cases/ar-03/dataset/LICENSE-PubTables-1M.txt).
