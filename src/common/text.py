from __future__ import annotations

import re


def remove_thought_chain(text: str) -> str:
    """Remove openPangu slow-thinking spans and keep the final answer."""
    if "[unused17]" in text:
        return text.split("[unused17]", 1)[1].strip()
    return re.sub(r"\[unused16\].*?\[unused17\]", "", text, flags=re.DOTALL).strip()


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def char_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def truncate_text(text: str, max_chars: int) -> str:
    return text if char_len(text) <= max_chars else text[:max_chars]
