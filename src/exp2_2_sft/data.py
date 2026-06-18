from __future__ import annotations

import itertools
from pathlib import Path

from src.common.io import write_jsonl


FALLBACK_COPYWRITING = [
    {
        "instruction": "请为清新花果香调女士香水写一段小红书文案。",
        "input": "前调葡萄柚和梨，中调茉莉与牡丹，尾调带一丝麝香。",
        "output": "这瓶花果香真的很适合春夏！刚喷出来是明亮的葡萄柚和梨，干净又有活力；过一会儿茉莉和牡丹慢慢出来，温柔但不甜腻。尾调的麝香让整体更贴肤，通勤和约会都很合适。",
        "keywords": ["葡萄柚", "茉莉", "牡丹", "麝香"],
    },
    {
        "instruction": "请为补水面霜写一段小红书种草文案。",
        "input": "质地轻盈，含透明质酸和神经酰胺，适合干皮。",
        "output": "干皮姐妹可以看看这罐面霜。它不是厚重糊脸的质地，推开很轻盈，但保湿感很扎实。透明质酸负责补水，神经酰胺帮忙稳住屏障，晚上用完第二天脸颊不会紧绷，妆前薄涂也不会搓泥。",
        "keywords": ["透明质酸", "神经酰胺", "干皮"],
    },
    {
        "instruction": "请为便携咖啡杯写一段营销文案。",
        "input": "316不锈钢，保温6小时，防漏杯盖，适合通勤。",
        "output": "早八通勤也要有一口热咖啡。316不锈钢内胆安心耐用，保温约6小时，从出门到办公室都能保持刚好的温度。防漏杯盖放进包里更省心，轻巧容量适合日常通勤。",
        "keywords": ["316不锈钢", "保温", "防漏", "通勤"],
    },
]


def to_sft_record(record: dict, index: int = 0) -> dict:
    instruction = record.get("instruction") or record.get("prompt") or record.get("question") or "请生成一段中文文案。"
    input_text = record.get("input") or record.get("text") or ""
    output = record.get("output") or record.get("response") or record.get("answer") or record.get("target") or ""
    if not output and "data" in record:
        for turn in record.get("data", []):
            if turn.get("role") == "assistant":
                output = turn.get("content", "")
                break
    if not input_text and "data" in record:
        for turn in record.get("data", []):
            if turn.get("role") == "user":
                input_text = turn.get("content", "")
                break
    return {
        "id": record.get("id", f"sft_{index}"),
        "instruction": instruction.strip(),
        "input": input_text.strip(),
        "output": output.strip(),
        "keywords": record.get("keywords", []),
    }


def load_copywriting_records(env: dict[str, str], max_records: int) -> list[dict]:
    source_jsonl = env.get("SOURCE_JSONL", "").strip()
    if source_jsonl and Path(source_jsonl).exists():
        rows = []
        for line in Path(source_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                import json

                rows.append(json.loads(line))
        return [to_sft_record(row, i) for i, row in enumerate(rows) if to_sft_record(row, i)["output"]][:max_records]

    try:
        from datasets import load_dataset

        dataset_path = env.get("SOURCE_DATASET_PATH", "Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT")
        split = env.get("SOURCE_DATASET_SPLIT", "train")
        streaming = env.get("SOURCE_DATASET_STREAMING", "1").lower() in {"1", "true", "yes"}
        dataset = load_dataset(dataset_path, split=split, streaming=streaming)
        rows = []
        for index, record in enumerate(dataset):
            if record.get("repo_name") and record.get("repo_name") != "xhs/xhs":
                continue
            row = to_sft_record(record, index)
            if row["output"]:
                rows.append(row)
            if len(rows) >= max_records:
                break
        if rows:
            return rows
    except Exception:
        pass

    return [to_sft_record(row, i) for i, row in enumerate(FALLBACK_COPYWRITING * max(1, max_records), 0)][:max_records]


def write_sft_jsonl(path: str | Path, rows: list[dict]) -> Path:
    return write_jsonl(path, rows)


def multiscene_records() -> list[dict]:
    product = "清新花果香调女士香水，前调是葡萄柚和梨，中调是茉莉与牡丹，尾调带有一丝麝香。"
    platforms = [
        ("微博", "轻松口语化，100字以内", "夏天就该是这样一瓶香！葡萄柚和梨的清爽开场，接上茉莉与牡丹的温柔，尾调还有一点麝香贴肤感。出门前一喷，整个人都亮起来。"),
        ("天猫详情页", "强调卖点与转化，200字左右", "这款女士香水以清新花果香调打造明亮第一印象。前调葡萄柚与梨清爽开场，中调茉莉、牡丹柔和绽放，尾调麝香贴肤收束。适合通勤、约会与日常出行，让每一次靠近都留下自然优雅的记忆点。"),
        ("小红书", "真实体验，150字左右", "最近很爱这瓶花果香！刚喷是葡萄柚和梨的清爽感，不会甜腻；过一会儿茉莉和牡丹出来，整个人变得很温柔。尾调有一点麝香，贴肤又干净，夏天用真的很加分。"),
        ("品牌官网", "正式、优雅、权威，200字左右", "这款女士香水以清新花果香调呈现现代女性的明亮气质。葡萄柚与梨构成轻盈前调，茉莉与牡丹铺陈柔美花香，尾调麝香带来细腻而持久的贴肤余韵，适合多种日常与正式场景。"),
    ]
    rows = []
    for index, (platform, style, output) in enumerate(platforms):
        rows.append(
            {
                "id": f"multiscene_{index}",
                "instruction": f"请为{platform}生成推广文案，风格要求：{style}。",
                "input": product,
                "output": output,
                "platform": platform,
                "keywords": ["葡萄柚", "梨", "茉莉", "牡丹", "麝香"],
            }
        )
    return rows


def multitask_records(max_records: int) -> list[dict]:
    templates = [
        ("问答", "请回答问题：为什么防晒需要补涂？", "", "因为汗水、摩擦和时间会降低防晒膜的完整性，补涂可以维持防护效果。"),
        ("摘要", "请总结以下内容。", "这款咖啡杯采用316不锈钢，支持6小时保温，并配有防漏杯盖。", "咖啡杯采用316不锈钢，保温6小时，防漏便携。"),
        ("情感分析", "请判断评论情感并说明理由。", "质地清爽不粘，保湿也够。", "正向。评论肯定了清爽质地和保湿效果。"),
        ("推理", "请根据条件推理。", "如果下雨就带伞，今天下雨。", "应该带伞。"),
        ("文案", "请生成一段小红书文案。", "花果香女士香水，清新不甜腻。", "这瓶花果香太适合日常了，清新但不甜腻，通勤约会都能用。"),
    ]
    rows = []
    for index, item in zip(range(max_records), itertools.cycle(templates)):
        task, instruction, input_text, output = item
        rows.append(
            {
                "id": f"multitask_{index}",
                "task": task,
                "instruction": instruction,
                "input": input_text,
                "output": output,
                "keywords": [],
            }
        )
    return rows
