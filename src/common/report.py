from __future__ import annotations

from pathlib import Path

from src.common.io import write_text


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(str(row.get(column, "")) for column in columns) + " |" for row in rows]
    return "\n".join([header, sep, *body])


def write_report(path: str | Path, title: str, sections: dict[str, str]) -> Path:
    text = [f"# {title}", ""]
    for heading, body in sections.items():
        text.extend([f"## {heading}", "", body.strip(), ""])
    return write_text(path, "\n".join(text).strip() + "\n")
