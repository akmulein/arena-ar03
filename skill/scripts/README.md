# scripts

CLI итогового решения — зарегистрированный победитель [S08](../../case/ways/S08). Зависимости закреплены в [pyproject.toml](../../pyproject.toml), [uv.lock](../../uv.lock), [requirements.txt датасета](../../case/dataset/requirements.txt) и [requirements.txt метрики](../../case/metric/requirements.txt); runtime решателя — в [case/harness](../../case/harness).

- [recognize.py](recognize.py) — распознавание изображения в JSON и программная проверка результата.
- [demo.py](demo.py) — запуск задач через Hermes или проверка сохранённых сессий.

Из корня проекта после [установки моделей и Docker-окружения](../../README.md#запуск-решения-и-навыка):

```bash
.venv/bin/python -B skill/scripts/recognize.py --image skill/tests/inputs/PMC4967509_3.jpg --output /tmp/ar03-answer.json --resources "$AR03_RESOURCES"
.venv/bin/python -B skill/scripts/recognize.py --verify /tmp/ar03-answer.json --source-image skill/tests/inputs/PMC4967509_3.jpg
```

Датасет кампании и LLM для прямого распознавания не нужны. [Тесты навыка](../tests/README.md).
