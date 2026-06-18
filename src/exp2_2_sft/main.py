from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from src.common.env import get_bool, get_int, load_env
from src.common.io import ensure_dir, read_jsonl, write_csv
from src.common.report import markdown_table, write_report
from src.exp2_2_sft.data import load_copywriting_records, write_sft_jsonl
from src.exp2_2_sft.evaluate import human_review_template, run_inference
from src.exp2_2_sft.homework import multiscene_analysis, multitask_analysis, prepare_multiscene, prepare_multitask


def prepare_data(env: dict[str, str]) -> Path:
    output_root = ensure_dir(env.get("OUTPUT_ROOT", "outputs/exp2_2"))
    max_records = get_int(env, "MAX_TRAIN_RECORDS", 1507)
    rows = load_copywriting_records(env, max_records)
    return write_sft_jsonl(Path(output_root) / "data" / "train_sft.jsonl", rows)


def build_accelerate_command(env_path: str, env: dict[str, str]) -> list[str]:
    return [
        "accelerate",
        "launch",
        "--num_processes",
        env.get("NUM_PROCESSES", "4"),
        "--mixed_precision",
        "bf16" if get_bool(env, "BF16", True) else "fp16",
        "-m",
        "src.exp2_2_sft.train",
        "--env",
        env_path,
    ]


def run_full(env_path: str, env: dict[str, str], *, skip_train: bool = False) -> Path:
    output_root = ensure_dir(env.get("OUTPUT_ROOT", "outputs/exp2_2"))
    train_path = prepare_data(env)
    train_rows = read_jsonl(train_path)
    checkpoint = Path(output_root) / "checkpoints" / "openpangu_sft"
    if not skip_train and env.get("RUN_MODE", "smoke") != "smoke" and not get_bool(env, "DRY_RUN", False):
        command = build_accelerate_command(env_path, env)
        subprocess.run(command, check=True)
    gen_path, metrics_path, summary = run_inference(env, model_path=checkpoint)
    human_path = write_csv(Path(output_root) / "human_review" / "copywriting_human_review.csv", human_review_template(read_jsonl(gen_path)))
    sections = {
        "Run Settings": (
            f"- run_mode: `{env.get('RUN_MODE', 'smoke')}`\n"
            f"- train_records: `{len(train_rows)}`\n"
            f"- seq_length: `{env.get('SEQ_LENGTH', '4096')}`\n"
            f"- train_steps: `{env.get('TRAIN_STEPS', '100')}`\n"
            f"- learning_rate: `{env.get('LEARNING_RATE', '5e-5')}`"
        ),
        "Artifacts": f"- train_jsonl: `{train_path}`\n- generations: `{gen_path}`\n- metrics: `{metrics_path}`\n- human_review: `{human_path}`",
        "Metric Summary": markdown_table([summary], list(summary.keys())) if summary else "",
    }
    return write_report(Path(output_root) / "report_exp2_2.md", "Experiment 2-2 SFT Report", sections)


def run_homework(env: dict[str, str], *, mode: str) -> Path:
    output_root = ensure_dir(env.get("OUTPUT_ROOT", "outputs/exp2_2"))
    sections = {}
    if mode in {"multiscene", "all"}:
        data_path = prepare_multiscene(output_root)
        review_path = multiscene_analysis(output_root)
        sections["Multi-Scene Copywriting"] = f"- sft_data: `{data_path}`\n- review_template: `{review_path}`"
    if mode in {"multitask", "all"}:
        data_path = prepare_multitask(output_root, get_int(env, "MULTITASK_MAX_RECORDS", 10000))
        mix_path = multitask_analysis(output_root, get_int(env, "MULTITASK_MAX_RECORDS", 10000))
        sections["Massive Instruction Tuning"] = f"- sft_data: `{data_path}`\n- task_mix: `{mix_path}`"
    return write_report(Path(output_root) / f"report_exp2_2_homework_{mode}.md", f"Experiment 2-2 Homework {mode}", sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--homework", choices=["multiscene", "multitask", "all"], default="")
    args = parser.parse_args(argv)
    env = load_env(args.env)
    if args.homework:
        report = run_homework(env, mode=args.homework)
    elif args.prepare_only:
        report = prepare_data(env)
    else:
        report = run_full(args.env, env, skip_train=args.skip_train)
    print(f"wrote: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
