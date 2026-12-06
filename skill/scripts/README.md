# scripts

CLI итогового решения S08. Python-зависимости закреплены в `pyproject.toml`, `uv.lock`, `case/dataset/requirements.txt` и `case/metric/requirements.txt`. Среда решателя описана в `case/harness/`.

| Скрипт | Назначение |
|---|---|
| `recognize.py` | Распознавание изображения в JSON и проверка структуры |
| `demo.py` | Запуск двух задач Hermes или проверка сохранённых сессий |
| `demo_metrics.py` | Оценка предсказаний по официальным эталонам |
| `demo_gallery.py` | Подготовка демонстрационных страниц, оценивание и построение визуального отчёта |
| `demo_visualize.py` | Отображение структуры, текста и ошибок ячеек |

Из корня проекта после [установки моделей и Docker](../../README.md#запуск-решения-и-навыка):

```bash
.venv/bin/python -B skill/scripts/recognize.py --image skill/tests/inputs/PMC4967509_3.jpg --output /tmp/ar03-answer.json --resources "$AR03_RESOURCES"
.venv/bin/python -B skill/scripts/recognize.py --verify /tmp/ar03-answer.json --source-image skill/tests/inputs/PMC4967509_3.jpg
```

Для прямого распознавания не нужны LLM и данные кампании. [Команды демонстрации и оценки девяти страниц](../tests/README.md).
