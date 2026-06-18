from __future__ import annotations

from collections import Counter
from typing import Iterable

try:
    import jieba
except Exception:  # pragma: no cover
    jieba = None

from src.common.text import char_len


def tokenize_zh(text: str) -> list[str]:
    if jieba is None:
        return [ch for ch in text if not ch.isspace()]
    return [tok for tok in jieba.cut(text) if tok.strip()]


def repetition_ratio(text: str, n: int = 2) -> float:
    tokens = tokenize_zh(text)
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(len(grams), 1)


def keyword_coverage(text: str, keywords: Iterable[str]) -> float:
    keys = [key for key in keywords if key]
    if not keys:
        return 1.0
    hits = sum(1 for key in keys if key in text)
    return hits / len(keys)


def forbidden_word_hits(text: str, forbidden_words: Iterable[str]) -> int:
    return sum(text.count(word) for word in forbidden_words if word)


def lexical_diversity(text: str) -> float:
    tokens = tokenize_zh(text)
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def evaluate_generations(
    rows: list[dict],
    *,
    text_key: str = "generation",
    min_chars: int = 0,
    max_chars: int = 150,
    forbidden_words: Iterable[str] = (),
) -> list[dict]:
    metrics = []
    for index, row in enumerate(rows):
        text = str(row.get(text_key, ""))
        keywords = row.get("keywords", [])
        if isinstance(keywords, str):
            keywords = [part.strip() for part in keywords.split(",") if part.strip()]
        length = char_len(text)
        metrics.append(
            {
                "id": row.get("id", index),
                "length": length,
                "length_ok": int(min_chars <= length <= max_chars),
                "repetition_2gram": round(repetition_ratio(text, 2), 6),
                "repetition_3gram": round(repetition_ratio(text, 3), 6),
                "keyword_coverage": round(keyword_coverage(text, keywords), 6),
                "lexical_diversity": round(lexical_diversity(text), 6),
                "forbidden_hits": forbidden_word_hits(text, forbidden_words),
            }
        )
    return metrics


def summarize_metric_rows(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    numeric_keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {f"avg_{key}": round(sum(float(row[key]) for row in rows) / len(rows), 6) for key in numeric_keys}
