from __future__ import annotations

from pathlib import Path

from src.common.io import write_csv, write_jsonl
from src.exp2_2_sft.data import multiscene_records, multitask_records, write_sft_jsonl


def prepare_multiscene(output_root: str | Path) -> Path:
    return write_sft_jsonl(Path(output_root) / "homework" / "multiscene_sft.jsonl", multiscene_records())


def prepare_multitask(output_root: str | Path, max_records: int) -> Path:
    return write_sft_jsonl(Path(output_root) / "homework" / "multitask_sft.jsonl", multitask_records(max_records))


def multiscene_analysis(output_root: str | Path) -> Path:
    rows = []
    for row in multiscene_records():
        rows.append(
            {
                "platform": row["platform"],
                "style_target": row["instruction"],
                "length": len(row["output"]),
                "style_consistency_manual_1_5": "",
                "semantic_consistency_manual_1_5": "",
                "length_control_manual_1_5": "",
                "comment": "",
            }
        )
    return write_csv(Path(output_root) / "homework" / "multiscene_review.csv", rows)


def multitask_analysis(output_root: str | Path, max_records: int) -> Path:
    counts: dict[str, int] = {}
    for row in multitask_records(max_records):
        counts[row["task"]] = counts.get(row["task"], 0) + 1
    rows = [{"task": task, "records": count, "sampling_strategy": "round_robin"} for task, count in sorted(counts.items())]
    return write_csv(Path(output_root) / "homework" / "multitask_mix.csv", rows)
