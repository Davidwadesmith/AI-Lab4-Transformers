from __future__ import annotations


def baseline_prompt(item: dict) -> str:
    keywords = "、".join(item["keywords"])
    return f"""你是一位资深豆瓣影评人。
任务：根据给定的结构化信息，写一条300-450字的中文影评，风格、情感、关键词必须与信息完全一致。

电影：{item['title']}
评价维度：{item['aspect']}
情感类别：{item['sentiment']}
情感强度（1-5）：{item['intensity']}
关键词：{keywords}
英文评论参考：{item['source_text']}

输出要求：
必须覆盖全部关键词，不得新增电影里没有的情节；
直接输出正文，不要标题，不要带“影评：”前缀。"""


def improved_prompt(item: dict) -> str:
    keywords = "、".join(item["keywords"])
    return f"""你是一位克制、可信的中文影评编辑。请把英文评论转写为中文影评，不要编造剧情。

输入信息：
- 电影：{item['title']}
- 情感：{item['sentiment']}，强度{item['intensity']}/5
- 重点维度：{item['aspect']}
- 必须自然覆盖的关键词：{keywords}
- 英文评论：{item['source_text']}

写作约束：
1. 只根据输入信息展开评价，不补充演员名、票房、获奖、具体桥段等未知事实。
2. 结构为“总体判断 -> 2个具体评价点 -> 适合/不适合人群”。
3. 语言自然，避免堆砌关键词。
4. 字数控制在300-450个中文字符。

请直接输出影评正文。"""


def prompt_messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def deterministic_generation(item: dict, *, improved: bool) -> str:
    tone = "值得推荐" if item["label"] == 1 else "并不理想"
    keywords = "、".join(item["keywords"])
    if improved:
        return (
            f"{item['title']}整体观感{tone}。影片围绕{item['aspect']}展开评价时，最明显的感受是"
            f"{keywords}之间的配合比较清楚，情绪表达也与原始评论保持一致。它没有刻意拔高主题，"
            f"而是把观众能直接感受到的优点和问题说清楚。对看重{item['keywords'][0]}的观众来说，"
            f"这部片的取舍会比较鲜明；如果期待复杂反转或额外设定，则需要降低预期。"
        )
    return (
        f"{item['title']}是一部情感倾向{item['sentiment']}的电影，评价重点包括{keywords}。"
        f"从评论信息看，它的整体体验{tone}，观众会明显注意到{item['aspect']}带来的影响。"
        f"影片给人的印象比较直接，优缺点都集中在这些维度上。"
    )
