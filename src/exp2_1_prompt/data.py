from __future__ import annotations

import random


FALLBACK_IMDB = [
    {
        "text": "A moving story with strong performances and a hopeful ending.",
        "label": 1,
        "title": "光影之间",
        "aspect": "表演、节奏、情绪",
        "keywords": ["表演", "希望", "节奏"],
    },
    {
        "text": "The plot is dull, the characters are thin, and the ending feels forced.",
        "label": 0,
        "title": "迷雾尽头",
        "aspect": "剧情、人物、结尾",
        "keywords": ["剧情", "人物", "结尾"],
    },
    {
        "text": "Visually impressive but emotionally empty.",
        "label": 0,
        "title": "星河回声",
        "aspect": "视觉、情感、叙事",
        "keywords": ["视觉", "情感", "叙事"],
    },
    {
        "text": "A warm, funny, and carefully acted film.",
        "label": 1,
        "title": "夏日来信",
        "aspect": "幽默、表演、温度",
        "keywords": ["幽默", "表演", "温暖"],
    },
    {
        "text": "Too long and repetitive, with little payoff.",
        "label": 0,
        "title": "漫长告别",
        "aspect": "篇幅、重复、回报",
        "keywords": ["篇幅", "重复", "回报"],
    },
]


def sentiment_name(label: int) -> str:
    return "正向" if int(label) == 1 else "负向"


def load_imdb_samples(dataset_name: str, sample_size: int, seed: int) -> list[dict]:
    try:
        from datasets import load_dataset

        dataset = load_dataset(dataset_name, split="train")
        indices = list(range(len(dataset)))
        random.Random(seed).shuffle(indices)
        rows = []
        for idx in indices[:sample_size]:
            record = dataset[int(idx)]
            label = int(record.get("label", 0))
            rows.append(
                {
                    "text": record.get("text", ""),
                    "label": label,
                    "title": f"IMDB样本{idx}",
                    "aspect": "剧情、人物、视听语言",
                    "keywords": ["剧情", "人物", "情绪"],
                }
            )
        return rows
    except Exception:
        rng = random.Random(seed)
        rows = FALLBACK_IMDB.copy()
        rng.shuffle(rows)
        return rows[:sample_size]


def to_prompt_items(samples: list[dict]) -> list[dict]:
    items = []
    for index, sample in enumerate(samples):
        items.append(
            {
                "id": f"imdb_{index}",
                "title": sample["title"],
                "source_text": sample["text"],
                "label": int(sample["label"]),
                "sentiment": sentiment_name(int(sample["label"])),
                "aspect": sample.get("aspect", "剧情、人物、情绪"),
                "intensity": 4 if int(sample["label"]) == 1 else 2,
                "keywords": sample.get("keywords", ["剧情", "人物", "情绪"]),
            }
        )
    return items
