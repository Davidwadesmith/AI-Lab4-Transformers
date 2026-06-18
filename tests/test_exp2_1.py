import unittest

from src.exp2_1_prompt.data import load_imdb_samples, to_prompt_items
from src.exp2_1_prompt.homework import local_judge_score, prompt_sensitivity_rows
from src.exp2_1_prompt.prompts import baseline_prompt, deterministic_generation, improved_prompt


class Exp21Tests(unittest.TestCase):
    def test_to_prompt_items_maps_sentiment(self):
        items = to_prompt_items([{"text": "good", "label": 1, "title": "A", "keywords": ["表演"]}])
        self.assertEqual(items[0]["sentiment"], "正向")

    def test_fallback_imdb_loads(self):
        samples = load_imdb_samples("__missing_dataset__", 2, 42)
        self.assertEqual(len(samples), 2)

    def test_prompts_include_required_fields(self):
        item = to_prompt_items([{"text": "bad", "label": 0, "title": "A", "keywords": ["剧情"]}])[0]
        self.assertIn("300-450", baseline_prompt(item))
        self.assertIn("不要编造", improved_prompt(item))

    def test_deterministic_generation(self):
        item = to_prompt_items([{"text": "bad", "label": 0, "title": "A", "keywords": ["剧情"]}])[0]
        text = deterministic_generation(item, improved=True)
        self.assertIn("A", text)
        self.assertIn("剧情", text)

    def test_local_judge_score(self):
        score = local_judge_score({"id": "x", "generation": "值得推荐" * 80, "label": 1, "keyword_coverage": 1.0})
        self.assertGreaterEqual(score["total_score"], 60)

    def test_prompt_sensitivity_rows(self):
        rows = prompt_sensitivity_rows([{"id": "a"}])
        self.assertEqual({row["factor"] for row in rows}, {"baseline", "constraints", "structure", "fewshot"})


if __name__ == "__main__":
    unittest.main()
