# Результаты кампании main-01

Кампания завершена: 15/15 зарегистрированных решений, 5/5 финалистов оценены на private. Победитель — [S08](../../case/ways/S08).

| Решение | Train | Public | Private |
|---|---:|---:|---:|
| Baseline (S01 на train/public) | 0,804262 | 0,779644 | 0,761658 |
| S08 | 0,838307 | 0,835311 | 0,819086 |

Метрика: средний TEDS по 100/100/200 страницам; private — одинаковые 200 страниц для baseline и финалистов, с нулевыми оценками. Прирост S08: +5,74 п.п.

![Эволюция public/train](figures/evolution.svg)

| Файл | Содержание |
|---|---|
| [RESULTS.md](RESULTS.md), [results.csv](results.csv), [results.json](results.json) | Полный отчёт и агрегаты |
| [history.json](history.json), [lineage.svg](figures/lineage.svg), [auc.svg](figures/auc.svg) | Журнал, родословная, AUC |
| [private-comparison.svg](figures/private-comparison.svg), [quality.svg](figures/quality.svg) | Сравнение финалистов и диагностических метрик |
| [board/](board), [traces/](traces/README.md), [snapshots/](snapshots/README.md) | Выводы, ревью, трейсы и исходные ZIP |

[Условия](../../case/campaign/campaign.md) · [Исходники кандидатов](../../case/ways/README.md) · [Воспроизведение](../../case/REPRODUCE.md)
