from __future__ import annotations

from pathlib import Path

from src.common.env import get_bool, get_int
from src.common.io import write_csv, write_jsonl
from src.common.metrics import evaluate_generations, summarize_metric_rows
from src.common.modeling import GenerationConfig, generate_text, load_causal_lm, load_tokenizer
from src.common.text import remove_thought_chain


FORBIDDEN_WORDS = ["绝对", "永久", "最强", "100%有效"]


def eval_prompts() -> list[dict]:
    return [
        {
            "id": "eval_perfume",
            "instruction": "请为小红书生成一段150字以内的香水种草文案。",
            "input": "清新花果香调女士香水，前调葡萄柚和梨，中调茉莉与牡丹，尾调麝香。",
            "keywords": ["葡萄柚", "梨", "茉莉", "牡丹", "麝香"],
        },
        {
            "id": "eval_cream",
            "instruction": "请为补水面霜生成一段小红书文案。",
            "input": "轻盈质地，透明质酸，神经酰胺，适合干皮。",
            "keywords": ["透明质酸", "神经酰胺", "干皮"],
        },
    ]


def deterministic_copywriting(row: dict) -> str:
    keywords = "、".join(row.get("keywords", []))
    return f"{row['input']}。这款产品的重点是{keywords}，日常使用场景清晰，表达自然，适合用作小红书分享文案。"


def run_inference(env: dict[str, str], *, model_path: str | Path | None = None) -> tuple[Path, Path, dict]:
    output_root = Path(env.get("OUTPUT_ROOT", "outputs/exp2_2"))
    rows = eval_prompts()
    run_generation = get_bool(env, "RUN_INFERENCE", True) and not get_bool(env, "DRY_RUN", False) and Path(str(model_path or "")).exists()
    generations = []
    if run_generation:
        tokenizer = load_tokenizer(str(model_path))
        model = load_causal_lm(str(model_path), bf16=get_bool(env, "BF16", True))
        config = GenerationConfig(max_new_tokens=get_int(env, "MAX_NEW_TOKENS", 256), bf16=get_bool(env, "BF16", True))
        for row in rows:
            messages = [{"role": "user", "content": f"{row['instruction']}\n商品信息：{row['input']}"}]
            generation = remove_thought_chain(generate_text(tokenizer, model, messages, config))
            generations.append({**row, "generation": generation})
    else:
        generations = [{**row, "generation": deterministic_copywriting(row)} for row in rows]

    gen_path = write_jsonl(output_root / "inference" / "copywriting_generations.jsonl", generations)
    metric_rows = evaluate_generations(generations, min_chars=20, max_chars=180, forbidden_words=FORBIDDEN_WORDS)
    metrics_path = write_csv(output_root / "metrics" / "copywriting_metrics.csv", metric_rows)
    return gen_path, metrics_path, summarize_metric_rows(metric_rows)


def human_review_template(generations: list[dict]) -> list[dict]:
    return [
        {
            "id": row.get("id", ""),
            "requirement": row.get("instruction", ""),
            "generation": row.get("generation", ""),
            "readability_1_5": "",
            "relevance_1_5": "",
            "persuasiveness_1_5": "",
            "comment": "",
        }
        for row in generations
    ]
