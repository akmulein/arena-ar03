# Baseline

Исходный CPU-пайплайн: выравнивание страницы → DocLayout-YOLO (детекция таблиц) → SLANet_plus (сетка и координаты ячеек) → PP-OCRv6_tiny_rec (OCR исходных вырезок ячеек) → преобразование координат и валидация JSON. OCR выполняется пакетами по 8 вырезок. Веса моделей не обучаются.

Baseline выбран как простой воспроизводимый каскад фиксированных моделей без дополнительных OCR-вариантов и эвристик S08. TEDS: train 0,804262, public 0,779644, private 0,761658.

Интерфейс — по [контракту runner Arena](../../../arena/common/runner-contract.md): [solve.py](solve.py) получает JSON-задание и печатает JSON-ответ. `--serve` поддерживает JSONL для Warm. [solution.json](solution.json) задаёт программный harness, реализация — в [runtime/](runtime).

S01 — зарегистрированный снимок исходного алгоритма. [Сравнение с S08](../../../results/main-01/RESULTS.md).
