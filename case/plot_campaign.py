"""Rebuild the publication figures from the frozen campaign aggregates (no OCR)."""

import argparse
import json
from html import escape
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "S01": ("Baseline",),
    "S02": ("Восстановление сетки", "Изоляция ошибок"),
    "S03": ("Построчный OCR", "Удаление линий"),
    "S04": ("Построчный OCR", "Без удаления линий"),
    "S05": ("Расширение", "вырезок ячеек"),
    "S06": ("Две вырезки", "Выбор по уверенности"),
    "S07": ("Третий вариант", "Построчное чтение"),
    "S08": ("Строки расширенной", "вырезки"),
    "S09": ("Привязка вырезок", "к линиям таблицы"),
    "S10": ("Масштабирование", "коротких ячеек"),
    "S11": ("Одностороннее", "расширение"),
    "S12": ("Согласие вариантов", "OCR"),
    "S13": ("Повторное чтение", "пустых ячеек"),
    "S14": ("Объединение ячеек", "по промежуткам"),
    "S15": ("Строгие условия", "объединения"),
}


def svg(width, height, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}">\n'
            f'<rect width="{width}" height="{height}" fill="white"/>\n'
            '<g font-family="DejaVu Sans, sans-serif" fill="#182b3a">\n'
            + '\n'.join(body) + '\n</g>\n</svg>\n')


def text(x, y, value, size=14, anchor="start", weight="normal", color="#182b3a"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{color}">{escape(str(value))}</text>')


def quality_curve(rows):
    return list(accumulate((row["public"]["score"] for row in rows), max))


def evolution(rows):
    best = quality_curve(rows)
    area = sum(best[1:])
    width, height = 1240, 650
    x0, y0, plot_w, plot_h = 80, 520, 1110, 410
    dx = plot_w / len(rows)

    def x(i):
        return x0 + (i + .5) * dx

    def y(value):
        return y0 - value * plot_h

    body = [text(32, 35, "Эволюция качества и public AUC", 25, weight="bold"),
            text(32, 60, "Фактические оценки и лучший public к каждому предложению", 15),
            text(32, 84, f"AUC без S01 = {area:.6f} (14 шагов), среднее = {area/14:.6f}", 15)]
    for n in range(6):
        value = n / 5
        yy = y(value)
        body += [f'<path d="M{x0} {yy}H{x0+plot_w}" stroke="#e0e7ed"/>',
                 text(x0 - 12, yy + 5, f"{value:.1f}", anchor="end")]
    # Proposal i owns a unit interval. S01 is a reference, not part of the area.
    for i in range(1, len(rows)):
        body.append(f'<rect x="{x0+i*dx:.3f}" y="{y(best[i]):.3f}" '
                    f'width="{dx:.3f}" height="{best[i]*plot_h:.3f}" fill="#d5eee3"/>')
    body += [f'<path d="M{x0} {y(1)}V{y0}H{x0+plot_w}" fill="none" stroke="#64748b"/>',
             text(20, 106, "TEDS", 13)]
    for split, color in (("train", "#64748b"), ("public", "#285b87")):
        coords = " ".join(f"{x(i):.3f},{y(row[split]['score']):.3f}"
                          for i, row in enumerate(rows))
        body.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                    'stroke-width="2.3"/>')
        for i, row in enumerate(rows):
            score = row[split]["score"]
            body.append(f'<circle cx="{x(i):.3f}" cy="{y(score):.3f}" r="4" '
                        f'fill="{color}"><title>{row["solution_id"]} {split}: '
                        f'{score:.6f}</title></circle>')
    step = f'M{x0+dx:.3f} {y(best[1]):.3f}'
    for i in range(1, len(rows)):
        step += f' H{x0+(i+1)*dx:.3f}'
        if i + 1 < len(rows):
            step += f' V{y(best[i+1]):.3f}'
    body.append(f'<path d="{step}" stroke="#087f5b" stroke-width="3" fill="none"/>')
    for i, row in enumerate(rows):
        body.append(text(x(i), y0 + 25, row["solution_id"], 13, "middle"))
    winner = max(range(len(rows)), key=lambda i: rows[i]["public"]["score"])
    body += [f'<path d="M{x(winner)} {y(best[winner])-5}v-32" stroke="#087f5b"/>',
             text(x(winner), y(best[winner])-39,
                  f"{rows[winner]['solution_id']}: {best[winner]:.6f}", 15, "middle", "bold"),
             text(x0+plot_w-8, y(best[-1])-17, "Плато после S08", 14, "end", color="#087f5b"),
             text(x(0), y0 + 44, "baseline", 12, "middle", color="#64748b")]
    for xx, name, color in [(80, "Train", "#64748b"), (240, "Public", "#285b87"),
                            (400, "Лучший public", "#087f5b")]:
        body += [f'<path d="M{xx} 587h35" stroke="{color}" stroke-width="3"/>',
                 text(xx+43, 592, name)]
    body += ['<rect x="660" y="577" width="30" height="16" fill="#d5eee3"/>',
             text(700, 591, "Площадь AUC: S02–S15"),
             text(80, 624, "S01 показан для сравнения. Каждый вариант занимает один шаг.", 13)]
    return svg(width, height, body)


TRACE_REGISTRATION = {
    "S01": (7, 56), "S02": (7, 87), "S03": (7, 114), "S04": (8, 31),
    "S05": (13, 89), "S06": (13, 127), "S07": (13, 155), "S08": (13, 181),
    "S09": (13, 219), "S10": (13, 245), "S11": (13, 277), "S12": (13, 319),
    "S13": (13, 367), "S14": (13, 399), "S15": (13, 433),
}


def lineage(rows):
    # Keep the root-to-winner path on a common row and place competing branches above/below.
    by_id = {row["solution_id"]: row for row in rows}
    levels = {}
    for row in rows:
        levels[row["solution_id"]] = 1 + max((levels[p] for p in row["parents"]), default=-1)
    y_slots = {"S01": 430, "S02": 430, "S03": 140, "S04": 245, "S05": 350,
               "S06": 475, "S07": 475, "S08": 475, "S09": 145, "S10": 475,
               "S11": 250, "S12": 355, "S13": 595, "S14": 710, "S15": 815}
    w, h = 218, 99
    pos = {k: (27 + 247*level, y_slots[k]) for k, level in levels.items()}
    path = {"S01", "S02", "S06", "S07", "S08"}
    finalists = {r["solution_id"] for r in rows if r["private"] is not None}
    body = [text(26, 32, "Родословная решений AR-03", 25, weight="bold"),
            text(26, 60, "Стрелка: родитель → потомок. В узлах: мутация, public TEDS и Δ."),
            text(26, 83, "Зелёный — путь к S08. Синяя рамка — другие финалисты. "
                         "Красный Δ — ухудшение."),
            text(26, 106, "Трейс: номер сессии и строки регистрации в part-001.jsonl."),
            '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" '
            'refY="4" orient="auto"><path d="M0 0L8 4L0 8z" fill="#8395a5"/>'
            '</marker></defs>']
    for row in rows:
        k = row["solution_id"]
        xx, yy = pos[k]
        for parent in row["parents"]:
            px, py = pos[parent]
            color = "#087f5b" if parent in path and k in path else "#8395a5"
            body.append(f'<path d="M{px+w} {py+h/2} C{px+w+18} {py+h/2},'
                        f'{xx-18} {yy+h/2},{xx-2} {yy+h/2}" fill="none" '
                        f'stroke="{color}" stroke-width="{3 if k in path else 1.5}" '
                        'marker-end="url(#arrow)"/>')
    for row in rows:
        k = row["solution_id"]
        xx, yy = pos[k]
        score = row["public"]["score"]
        parent = row["parents"][0] if row["parents"] else None
        delta = 100*(score-by_id[parent]["public"]["score"]) if parent else None
        stroke = "#087f5b" if k in path else "#285b87" if k in finalists else "#a4b1bd"
        fill = "#d5eee3" if k == "S08" else "#f0f8f4" if k in path else "white"
        body += [f'<rect x="{xx}" y="{yy}" width="{w}" height="{h}" rx="7" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="2"/>',
                 text(xx+11, yy+19, k + (" · победитель" if k == "S08" else ""), 14, weight="bold"),
                 text(xx+11, yy+37, LABELS[k][0], 13)]
        if len(LABELS[k]) > 1:
            body.append(text(xx+11, yy+53, LABELS[k][1], 13))
        body.append(text(xx+11, yy+74, f"Public {score:.6f}", 12, weight="bold"))
        if delta is not None:
            body.append(text(xx+w-9, yy+74, f"{delta:+.2f} п.п.", 12, "end",
                             color="#087f5b" if delta >= 0 else "#b42318"))
        session, line = TRACE_REGISTRATION[k]
        body.append(text(xx+11, yy+91, f"Трейс {session:02d}:{line}", 11, color="#52657a"))
    return svg(1510, 950, body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/main-01/results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/main-01/figures")
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    rows = data["solutions"]
    best = quality_curve(rows)
    if abs(sum(best[1:]) - data["public_auc"]["excluding_baseline_S01"]) > 1e-10:
        raise ValueError("AUC differs from recorded aggregate")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "evolution.svg").write_text(evolution(rows))
    (args.output / "lineage.svg").write_text(lineage(rows))
    print(f"AUC (S02–S15): {sum(best[1:]):.6f}; winner: {data['campaign']['winner']}")


if __name__ == "__main__":
    main()
