from __future__ import annotations

import argparse
from pathlib import Path

from src.common.env import get_bool, get_int, load_env
from src.common.io import ensure_dir, write_csv, write_jsonl
from src.common.metrics import evaluate_generations, summarize_metric_rows
from src.common.modeling import GenerationConfig, generate_text, load_causal_lm, load_tokenizer, resolve_model_name
from src.common.report import markdown_table, write_report
from src.common.text import remove_thought_chain
from src.exp2_1_prompt.data import load_imdb_samples, to_prompt_items
from src.exp2_1_prompt.homework import judge_rows, prompt_sensitivity_rows
from src.exp2_1_prompt.prompts import baseline_prompt, deterministic_generation, improved_prompt, prompt_messages


def _generate_rows(items: list[dict], *, run_generation: bool, env: dict[str, str], improved: bool) -> list[dict]:
    model_name = resolve_model_name(env.get("LOCAL_MODEL_PATH", ""), env.get("MODEL_NAME_OR_PATH", ""))
    tokenizer = model = None
    config = GenerationConfig(
        max_new_tokens=get_int(env, "MAX_NEW_TOKENS", 512),
        temperature=float(env.get("TEMPERATURE", "0.7")),
        top_p=float(env.get("TOP_P", "0.9")),
        bf16=get_bool(env, "BF16", True),
    )
    if run_generation:
        tokenizer = load_tokenizer(model_name)
        model = load_causal_lm(model_name, bf16=config.bf16)
    rows = []
    for item in items:
        prompt = improved_prompt(item) if improved else baseline_prompt(item)
        if run_generation and tokenizer is not None and model is not None:
            raw = generate_text(tokenizer, model, prompt_messages(prompt), config)
            generation = remove_thought_chain(raw)
        else:
            generation = deterministic_generation(item, improved=improved)
        rows.append({**item, "prompt_type": "improved" if improved else "baseline", "prompt": prompt, "generation": generation})
    return rows


def run(env: dict[str, str], *, homework: bool = False) -> Path:
    output_root = ensure_dir(env.get("OUTPUT_ROOT", "outputs/exp2_1"))
    samples = load_imdb_samples(env.get("IMDB_DATASET", "stanfordnlp/imdb"), get_int(env, "SAMPLE_SIZE", 5), get_int(env, "SEED", 42))
    items = to_prompt_items(samples)
    run_generation = get_bool(env, "RUN_GENERATION", False) and not get_bool(env, "DRY_RUN", False)

    baseline = _generate_rows(items, run_generation=run_generation, env=env, improved=False)
    improved = _generate_rows(items, run_generation=run_generation, env=env, improved=True)
    all_rows = baseline + improved
    generation_path = write_jsonl(Path(output_root) / "generations" / "prompt_generations.jsonl", all_rows)

    metric_rows = evaluate_generations(all_rows, min_chars=120, max_chars=500)
    metrics_path = write_csv(Path(output_root) / "metrics" / "prompt_metrics.csv", metric_rows)
    summary = summarize_metric_rows(metric_rows)

    human_rows = [
        {
            "id": row["id"],
            "prompt_type": row["prompt_type"],
            "movie": row["title"],
            "generation": row["generation"],
            "sentiment_consistency_1_5": "",
            "fluency_1_5": "",
            "keyword_coverage_1_5": "",
            "comment": "",
        }
        for row in all_rows
    ]
    human_path = write_csv(Path(output_root) / "human_review" / "prompt_human_review.csv", human_rows)

    sections = {
        "Run Settings": f"- run_generation: `{run_generation}`\n- sample_size: `{len(items)}`",
        "Artifacts": f"- generations: `{generation_path}`\n- metrics: `{metrics_path}`\n- human_review: `{human_path}`",
        "Metric Summary": markdown_table([summary], list(summary.keys())) if summary else "",
    }

    if homework:
        judge = judge_rows(
            all_rows,
            mode=env.get("JUDGE_MODE", "local"),
            model=env.get("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=env.get("OPENAI_BASE_URL", ""),
        )
        judge_path = write_csv(Path(output_root) / "homework" / "llm_as_judge.csv", judge)
        sensitivity = prompt_sensitivity_rows(items)
        sensitivity_path = write_csv(Path(output_root) / "homework" / "prompt_sensitivity.csv", sensitivity)
        sections["Homework"] = f"- llm_as_judge: `{judge_path}`\n- prompt_sensitivity: `{sensitivity_path}`"

    return write_report(Path(output_root) / "report_exp2_1.md", "Experiment 2-1 Prompt Engineering Report", sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("--homework", action="store_true")
    args = parser.parse_args(argv)
    env = load_env(args.env)
    report = run(env, homework=args.homework)
    print(f"wrote report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
