"""Deterministic visual diagnostics for AR-03 results (not a new quality metric)."""

import csv
import json
import math
import shutil
import textwrap
from collections import Counter
from difflib import SequenceMatcher
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw

# demo_metrics sets the existing metric runtime on sys.path.
from demo_metrics import digest, validate

from ar03_metric.evaluation.matching import match_tables  # noqa: E402
from ar03_metric.evaluation.metrics import cell_key  # noqa: E402

COLORS = {
    "exact": ("#D9F2E3", "#18794E"),
    "text": ("#FFF1C2", "#A15C00"),
    "extra": ("#FDE0DF", "#B42318"),
    "missing": ("#E8ECF1", "#667085"),
}
LABELS = {
    "exact": "Exact cell (span + normalized text)",
    "text": "Same span, different text",
    "extra": "Predicted span absent in reference",
    "missing": "Reference span absent in prediction",
}
FIELDS = (
    ("teds", "TEDS"), ("teds_struct", "TEDS-Struct"), ("cell_f1", "Cell F1"),
    ("numeric_accuracy", "Numeric Accuracy"), ("detection_precision", "Det. Precision"),
    ("detection_recall", "Det. Recall"), ("detection_f1", "Det. F1"),
)


def classify(predicted, reference):
    """Exactly the metric's logical span and normalized-text equality rule."""
    def one(table, other, absent):
        keys = {cell_key(c, text=False): cell_key(c) for c in (other or {}).get("cells", [])}
        return {
            cell_key(c, text=False): (
                absent if cell_key(c, text=False) not in keys
                else "exact" if keys[cell_key(c, text=False)] == cell_key(c) else "text"
            )
            for c in (table or {}).get("cells", [])
        }
    return one(predicted, reference, "extra"), one(reference, predicted, "missing")


def pair_tables(prediction, reference):
    pred, truth = prediction["tables"], reference["tables"]
    matched = dict(match_tables(pred, truth))
    by_reference = {j: i for i, j in matched.items()}
    pairs = [(pred[by_reference[j]] if j in by_reference else None, table)
             for j, table in enumerate(truth)]
    pairs.extend((table, None) for i, table in enumerate(pred) if i not in matched)
    return pairs


def svg_text(x, y, value, size=14, *, color="#243247", weight="normal"):
    return (f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}">'
            f'{escape(str(value))}</text>')


def svg_document(width, height, items):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>'
            + "\n".join(items) + "</svg>\n")


def table_layout(table, col_width):
    if table is None:
        return 400, [], []
    heights = [34] * table["rows"]
    blocks = []
    for cell in table["cells"]:
        r0, r1, c0, c1 = cell_key(cell, text=False)
        width = (c1 - c0 + 1) * col_width
        lines = textwrap.wrap(cell["text"], width=max(8, int((width - 16) / 8)),
                              replace_whitespace=True, break_long_words=True) or [""]
        needed = 20 + len(lines) * 17
        current = sum(heights[r0:r1 + 1])
        if needed > current:
            heights[r1] += needed - current
        blocks.append((cell, lines))
    offsets = [0]
    for height in heights:
        offsets.append(offsets[-1] + height)
    return table["cols"] * col_width, offsets, blocks


def table_svg(path, page, index, pred, truth, pred_status, ref_status, row):
    cols = max((t["cols"] for t in (pred, truth) if t is not None), default=1)
    col_width = max(112, min(200, 880 // cols))
    panels = [("Reference", truth, ref_status), ("S08 prediction", pred, pred_status)]
    layouts = [table_layout(table, col_width) for _, table, _ in panels]
    width = max(650, sum(layout[0] for layout in layouts) + 64)
    height = max((layout[1][-1] if layout[1] else 50) for layout in layouts) + 160
    items = [svg_text(16, 27, f"{page} / table pair {index}", 19, weight="bold"),
             svg_text(16, 49, f'Page TEDS: {fmt(row["teds"])}  |  '
                      f'TEDS-Struct: {fmt(row["teds_struct"])}  |  '
                      f'Cell F1: {fmt(row["cell_f1"])}', 13)]
    x = 16
    for (label, table, statuses), (w, offsets, blocks) in zip(panels, layouts, strict=True):
        items.append(svg_text(x, 78, label, 16, weight="bold"))
        if table is None:
            items.append(svg_text(x, 113, "No corresponding table", 14, color="#B42318"))
        else:
            for cell, lines in blocks:
                r0, r1, c0, c1 = cell_key(cell, text=False)
                status = statuses[(r0, r1, c0, c1)]
                fill, stroke = COLORS[status]
                cx, cy = x + c0 * col_width, 90 + offsets[r0]
                cw, ch = (c1 - c0 + 1) * col_width, offsets[r1 + 1] - offsets[r0]
                items.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" '
                             f'fill="{fill}" stroke="{stroke}" stroke-width="0.8">'
                             f'<title>{escape(LABELS[status] + ": " + cell["text"])}</title>'
                             '</rect>')
                for i, line in enumerate(lines):
                    items.append(svg_text(cx + 7, cy + 18 + i * 17, line, 13))
        x += w + 32
    for i, (status, label) in enumerate((("exact", "Exact"), ("text", "Text differs"),
                                         ("extra", "Extra span"), ("missing", "Missing span"))):
        lx, ly = 16 + (i % 2) * 265, height - 41 + (i // 2) * 20
        fill, stroke = COLORS[status]
        items.append(f'<rect x="{lx}" y="{ly}" width="13" height="13" '
                     f'fill="{fill}" stroke="{stroke}"/>')
        items.append(svg_text(lx + 19, ly + 11, label, 12))
    # Full-size comparison is a vector; the separate HTML report also has selectable text.
    path.write_text(svg_document(width, height, items), encoding="utf-8")


def overlay(source, target, tables, statuses, detections=()):
    with Image.open(source) as image:
        canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for detection in detections:
        if "bbox" in detection:
            draw.rectangle(detection["bbox"], outline="#2563EB", width=3)
    missing_boxes = 0
    for table, status_map in zip(tables, statuses, strict=True):
        draw.rectangle(table["bbox"], outline="#172B4D", width=2)
        for cell in table["cells"]:
            box = cell.get("bbox")
            if (not box or len(box) != 4 or not all(math.isfinite(v) for v in box)
                    or box[2] <= box[0] or box[3] <= box[1]
                    or box[2] <= 0 or box[3] <= 0
                    or box[0] >= canvas.width or box[1] >= canvas.height):
                missing_boxes += 1
                continue
            draw.rectangle(box, outline=COLORS[status_map[cell_key(cell, text=False)]][1], width=2)
    canvas.save(target)
    return missing_boxes


def highlight_text(text, other):
    """Highlight changed characters; Cell F1 still compares the full normalized text."""
    text, other = " ".join(text.split()), " ".join(other.split())
    pieces = []
    for tag, start, end, _, _ in SequenceMatcher(None, text, other, autojunk=False).get_opcodes():
        part = escape(text[start:end])
        pieces.append(part if tag == "equal" or not part else f"<mark>{part}</mark>")
    return "".join(pieces)


def html_table(table, statuses, other=None):
    if table is None:
        return '<p class="absent">No corresponding table</p>'
    rows = [[] for _ in range(table["rows"])]
    counterparts = {cell_key(c, text=False): c["text"] for c in (other or {}).get("cells", [])}
    for c in sorted(table["cells"], key=lambda cell: (cell["r0"], cell["c0"])):
        key = cell_key(c, text=False)
        status = statuses[key]
        content = (highlight_text(c["text"], counterparts[key])
                   if status == "text" and key in counterparts else escape(c["text"]))
        rows[c["r0"]].append(
            f'<td class="{status}" title="{escape(LABELS[status], quote=True)}" '
            f'rowspan="{c["r1"] - c["r0"] + 1}" colspan="{c["c1"] - c["c0"] + 1}">'
            f'{content}</td>'
        )
    return "<table><tbody>" + "".join("<tr>" + "".join(row) + "</tr>" for row in rows) + (
        "</tbody></table>"
    )


def fmt(value):
    return "N/A" if value is None else f"{value:.4f}"


def metric_svg(path, pages):
    label_width, col_width = 180, 139
    width, height = label_width + len(FIELDS) * col_width + 14, 66 + 44 * len(pages)
    items = [svg_text(12, 23, "S08 | independent demonstration pages", 19, weight="bold")]
    for i, (_, name) in enumerate(FIELDS):
        items.append(svg_text(label_width + i * col_width, 51, name, 12, weight="bold"))
    for j, row in enumerate(pages):
        y = 66 + 44 * j
        items.append(svg_text(12, y + 15, row["image_id"], 13, weight="bold"))
        for i, (key, _) in enumerate(FIELDS):
            x, value = label_width + i * col_width, row[key]
            items.append(svg_text(x, y + 12, fmt(value), 12))
            if value is not None:
                items.append(f'<rect x="{x}" y="{y + 17}" width="118" height="8" '
                             'rx="3" fill="#E8ECF1"/>')
                items.append(f'<rect x="{x}" y="{y + 17}" width="{118 * value:.3f}" '
                             'height="8" rx="3" fill="#0E7490"/>')
    path.write_text(svg_document(width, height, items), encoding="utf-8")


def render(images, evaluation):
    summary = json.loads((evaluation / "metrics.json").read_text())
    provenance = json.loads((evaluation / "references/provenance.json").read_text())
    figures = evaluation / "figures"
    figures.mkdir(exist_ok=True)
    pages = summary["pages"]
    metric_svg(figures / "demo-metrics.svg", pages)
    fields = ["image_id", *(key for key, _ in FIELDS), "valid", "cell_correct",
              "cell_predicted", "cell_true", "numeric_correct", "numeric_total",
              "detection_tp", "detection_fp", "detection_fn", "recognition_error"]
    with (evaluation / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(pages)
    headers = ["Page", *(name for _, name in FIELDS)]
    md = ["# S08 — демонстрационные страницы", "", f'Режим: `{summary["mode"]}`. '
          f'Метрика: `{summary["metric_version"]}`. Выборка не является private кампании.',
          "", "![Метрики по страницам](figures/demo-metrics.svg)", "",
          "[Интерактивный HTML-отчёт (открыть локально)](report.html) · [CSV](metrics.csv) · "
          "[JSON](metrics.json)", "", "| " + " | ".join(headers) + " |",
          "| " + " | ".join(["---"] + ["---:"] * len(FIELDS)) + " |"]
    html = ['<!doctype html><html lang="en"><meta charset="utf-8">',
            '<title>AR-03 | S08 demo gallery</title><style>body{font:15px system-ui;'
            'margin:24px;color:#243247}h2{border-top:1px solid #ccd3dd;padding-top:18px}'
            '.row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}'
            '.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}'
            '.scroll{overflow:auto}img{max-width:100%;height:auto}table{border-collapse:collapse}'
            'td,th{border:1px solid #abb6c3;padding:6px;white-space:pre-wrap;'
            'overflow-wrap:anywhere;min-width:45px}figure{margin:0}a{color:#0e7490}'
            'mark{background:#F8B4B4;color:#681C15;text-decoration:underline}'
            '@media(max-width:800px){.row,.pair{grid-template-columns:1fr}}',
            "".join(f'.{key}{{background:{fill};border-color:{stroke}}}'
                    for key, (fill, stroke) in COLORS.items()), '</style><body>',
            '<h1>AR-03 | S08 demo gallery</h1>',
            f'<p>Mode: {escape(summary["mode"])}. Metric: {escape(summary["metric_version"])}. '
            'Illustrative pages, not campaign private.</p>',
            '<img src="figures/demo-metrics.svg" alt="Metrics for all pages">',
            '<p><a href="metrics.csv">CSV</a> · <a href="metrics.json">JSON</a></p>',
            '<p>Legend: ' + ' · '.join(f'<span class="{key}">{label}</span>'
                                     for key, label in LABELS.items()) + '</p>',
            '<p>Matching: table IoU ≥ 0.5 (frozen matcher), then identical logical cell spans. '
            'Whitespace is normalized as in Cell F1. No row/column realignment. '
            'Changed characters in same-span cells are marked in the HTML tables. '
            'Colors are diagnostics, not TEDS edit operations. Blue = raw detection box; '
            'dark = recognized/reference table box. Cell outlines are supplied JSON bboxes.</p>']
    for row in pages:
        values = [row["image_id"], *(fmt(row[key]) for key, _ in FIELDS)]
        md.append("| " + " | ".join(values) + " |")
    agg = summary["aggregate"]["statistics"]
    html.append('<p><strong>Aggregate:</strong> ' + ' · '.join(
        f'{name}: {fmt(agg[key])}' for key, name in FIELDS) + '</p>')
    md += ["| **Aggregate** | " + " | ".join(fmt(agg[key]) for key, _ in FIELDS) + " |",
           "", "TEDS — macro по страницам; Cell F1, числовая точность и детекция — micro. "
           "N/A: нет числовых ячеек в знаменателе страницы.", "",
           "Зелёный — совпадение диапазона и текста; жёлтый — тот же диапазон, другой текст; "
           "красный — предсказанный диапазон отсутствует в эталоне; серый — эталонный диапазон "
           "отсутствует в предсказании. Сопоставление таблиц по IoU ≥ 0,5, затем точное "
           "совпадение логических индексов (без выравнивания сдвинутых строк/столбцов). "
           "Цвета не являются операциями TEDS. Синий — детекция, тёмный — рамка таблицы; "
           "рамки ячеек взяты из JSON и не достраиваются.", ""]
    for row in pages:
        page = row["image_id"]
        if not page or Path(page).name != page:
            raise ValueError("Invalid image ID")
        source = images / f"{page}.jpg"
        ref_path = evaluation / "references" / f"{page}.json"
        answer_path = evaluation / "answers" / f"{page}.json"
        if (digest(source.read_bytes()) != provenance[page]["image_sha256"]
                or digest(ref_path.read_bytes()) != provenance[page]["reference_sha256"]
                or digest(answer_path.read_bytes()) != row["answer_sha256"]):
            raise ValueError(f"Image/reference/answer hash mismatch: {page}")
        truth = validate(json.loads(ref_path.read_text()))
        answer = json.loads(answer_path.read_text())
        pred = validate(answer["prediction"]) if row["valid"] else {"tables": []}
        pairs = pair_tables(pred, truth)
        pred_maps, ref_maps = {}, {}
        pair_data = []
        for index, (p, t) in enumerate(pairs, 1):
            ps, ts = classify(p, t)
            if p is not None:
                pred_maps[id(p)] = ps
            if t is not None:
                ref_maps[id(t)] = ts
            name = f"{page}-table-{index:02d}.svg"
            table_svg(figures / name, page, index, p, t, ps, ts, row)
            pair_data.append((index, name, p, t, ps, ts))
        counts = Counter(status for mapping in pred_maps.values() for status in mapping.values())
        missing = sum(s == "missing" for mapping in ref_maps.values() for s in mapping.values())
        if counts["exact"] != row["cell_correct"]:
            raise ValueError(f"Visual cell matching disagrees with frozen metric: {page}")
        shutil.copyfile(source, figures / f"{page}-source.jpg")
        p_missing = overlay(source, figures / f"{page}-prediction.png", pred["tables"],
                            [pred_maps[id(t)] for t in pred["tables"]], answer["detections"])
        t_missing = overlay(source, figures / f"{page}-reference.png", truth["tables"],
                            [ref_maps[id(t)] for t in truth["tables"]])
        md += [f"## {page}", "", f'Ячейки: {row["cell_predicted"]} / {row["cell_true"]}; '
               f'точных: {counts["exact"]}; текст отличается: {counts["text"]}; '
               f'лишние диапазоны: {counts["extra"]}; пропущенные диапазоны: {missing}.', "",
               f'[Исходник](figures/{page}-source.jpg) · '
               f'[Эталонные рамки](figures/{page}-reference.png) · '
               f'[Предсказанные рамки](figures/{page}-prediction.png) · '
               f'[JSON](answers/{page}.json) · [Метрики](metrics/{page}.json)', "",
               f'![Предсказанные рамки таблиц и ячеек](figures/{page}-prediction.png)', ""]
        html += [f'<h2>{escape(page)}</h2>',
                 f'<p>Cells predicted/reference: {row["cell_predicted"]}/{row["cell_true"]}; '
                 f'exact: {counts["exact"]}; different text: {counts["text"]}; '
                 f'extra spans: {counts["extra"]}; missing spans: {missing}. '
                 f'Valid: {row["valid"]}; recognition error: {row["recognition_error"]}. '
                 f'Unplottable cell boxes (prediction/reference): {p_missing}/{t_missing}.</p>',
                 '<p>' + ' · '.join(f'{name}: {fmt(row[key])}' for key, name in FIELDS) + '</p>',
                 '<div class="row">' + ''.join(
                     f'<figure><figcaption>{label}</figcaption><a href="figures/{page}-{suffix}">'
                     f'<img src="figures/{page}-{suffix}" alt="{label}"></a></figure>'
                     for label, suffix in (("Source page", "source.jpg"),
                                           ("Reference cells", "reference.png"),
                                           ("S08 predicted cells", "prediction.png"))) + '</div>']
        for index, name, p, t, ps, ts in pair_data:
            md += [f"### Таблица {index}", "", f"![Эталон и S08](figures/{name})", ""]
            html += [f'<h3>Table pair {index} · <a href="figures/{name}">SVG</a></h3>',
                     '<div class="pair"><section class="scroll"><h4>Reference</h4>'
                     + html_table(t, ts, p) + '</section><section class="scroll">'
                     '<h4>S08 prediction</h4>' + html_table(p, ps, t) + '</section></div>']
    (evaluation / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (evaluation / "report.html").write_text("\n".join(html) + "</body></html>\n", encoding="utf-8")
