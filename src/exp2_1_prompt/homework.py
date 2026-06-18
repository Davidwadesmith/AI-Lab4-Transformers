from __future__ import annotations

import json
import os

from src.common.metrics import lexical_diversity
from src.common.text import char_len


def local_judge_score(row: dict) -> dict:
    text = row.get("generation", "")
    sentiment_ok = row.get("sentiment", "") in text or ("值得" in text and row.get("label") == 1) or ("不" in text and row.get("label") == 0)
    length = char_len(text)
    diversity = lexical_diversity(text)
    score = 0
    score += 40 if sentiment_ok else 20
    score += 20 if 250 <= length <= 550 else 10 if 150 <= length <= 650 else 0
    score += min(20, int(diversity * 30))
    score += 20 if row.get("keyword_coverage", 0) >= 0.8 else 10
    return {
        "id": row.get("id", ""),
        "judge_mode": "local",
        "total_score": min(score, 100),
        "sentiment_consistency": 40 if sentiment_ok else 20,
        "length_score": 20 if 250 <= length <= 550 else 10 if 150 <= length <= 650 else 0,
        "diversity_score": min(20, int(diversity * 30)),
        "comment": "本地规则评分，用于无API环境下复现实验流程。",
    }


def openai_judge_score(row: dict, *, model: str, base_url: str = "") -> dict:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url=base_url or None)
    prompt = {
        "role": "user",
        "content": (
            "你是一位严格、公正的影评评分专家。请对生成影评按JSON评分，字段包括"
            "total_score, sentiment_consistency, fluency, length_score, diversity_score, comment。\n"
            f"目标情感：{row.get('sentiment')}\n关键词：{row.get('keywords')}\n影评：{row.get('generation')}"
        ),
    }
    response = client.chat.completions.create(
        model=model,
        messages=[prompt],
        response_format={"type": "json_object"},
        temperature=0,
    )
    data = json.loads(response.choices[0].message.content or "{}")
    data["id"] = row.get("id", "")
    data["judge_mode"] = "openai"
    return data


def judge_rows(rows: list[dict], *, mode: str, model: str, base_url: str = "") -> list[dict]:
    scores = []
    for row in rows:
        if mode == "openai" and os.environ.get("OPENAI_API_KEY"):
            scores.append(openai_judge_score(row, model=model, base_url=base_url))
        else:
            scores.append(local_judge_score(row))
    return scores


def prompt_sensitivity_rows(items: list[dict]) -> list[dict]:
    factors = [
        ("baseline", "基础角色+任务+输出要求"),
        ("constraints", "增加事实约束、字数约束、禁止编造"),
        ("structure", "增加结构化输出顺序"),
        ("fewshot", "增加少样本示例"),
    ]
    rows = []
    for item in items:
        for factor, description in factors:
            rows.append(
                {
                    "id": f"{item['id']}_{factor}",
                    "item_id": item["id"],
                    "factor": factor,
                    "description": description,
                    "expected_effect": {
                        "baseline": "可跑通，但更容易泛化补充无关细节。",
                        "constraints": "降低幻觉，长度更稳定。",
                        "structure": "提升可读性和评价点完整度。",
                        "fewshot": "风格更一致，但可能模仿示例内容。",
                    }[factor],
                }
            )
    return rows
