"""Convert cached native PubTables annotations to the shared table schema."""

from ar03_solver.common.schema import validate


def pixel_bbox(values, page_bbox, width: int, height: int) -> list[float]:
    """Map a PDF box to the original page image without changing rounding."""
    x0, y0, x1, y1 = page_bbox
    return [
        (values[0] - x0) * width / (x1 - x0),
        (values[1] - y0) * height / (y1 - y0),
        (values[2] - x0) * width / (x1 - x0),
        (values[3] - y0) * height / (y1 - y0),
    ]


def convert_cell(cell: dict, page_bbox, width: int, height: int) -> dict:
    rows = sorted(cell["row_nums"])
    cols = sorted(cell["column_nums"])
    if rows != list(range(rows[0], rows[-1] + 1)) or cols != list(
        range(cols[0], cols[-1] + 1)
    ):
        raise ValueError("nonrectangular source cell")

    return {
        "r0": rows[0],
        "r1": rows[-1],
        "c0": cols[0],
        "c1": cols[-1],
        "text": cell["pdf_text_content"],
        "bbox": pixel_bbox(cell["pdf_bbox"], page_bbox, width, height),
    }


def convert(tables: list[dict], width: int, height: int) -> dict:
    """Convert all tables on a page; reject pages with excluded annotations."""
    converted = []
    for table in tables:
        if table["exclude_for_detection"] or table["exclude_for_structure"]:
            raise ValueError("excluded source annotation")

        page_bbox = table["pdf_full_page_bbox"]
        cells = [
            convert_cell(cell, page_bbox, width, height)
            for cell in table["cells"]
        ]
        converted.append(
            {
                "bbox": pixel_bbox(
                    table["pdf_table_bbox"], page_bbox, width, height
                ),
                "rows": len(table["rows"]),
                "cols": len(table["columns"]),
                "cells": cells,
            }
        )

    return validate({"tables": converted})
