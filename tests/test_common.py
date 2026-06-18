import tempfile
import unittest
from pathlib import Path

from src.common.env import get_bool, load_env
from src.common.metrics import evaluate_generations, keyword_coverage, repetition_ratio
from src.common.text import remove_thought_chain


class CommonTests(unittest.TestCase):
    def test_load_env_parses_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.env"
            path.write_text("A=1\nexport B=\"two words\"\n# ignored\n", encoding="utf-8")

            env = load_env(path, update_os=False)

        self.assertEqual(env["A"], "1")
        self.assertEqual(env["B"], "two words")

    def test_get_bool(self):
        self.assertTrue(get_bool({"X": "yes"}, "X"))
        self.assertFalse(get_bool({"X": "0"}, "X"))
        self.assertTrue(get_bool({}, "X", True))

    def test_remove_thought_chain_keeps_final_answer(self):
        text = "prefix [unused16] reason [unused17] final answer"
        self.assertEqual(remove_thought_chain(text), "final answer")

    def test_keyword_coverage(self):
        self.assertEqual(keyword_coverage("葡萄柚和茉莉很清新", ["葡萄柚", "茉莉"]), 1.0)
        self.assertEqual(keyword_coverage("葡萄柚很清新", ["葡萄柚", "茉莉"]), 0.5)

    def test_repetition_ratio_detects_repeats(self):
        self.assertGreater(repetition_ratio("好 好 好 好", 1), 0)

    def test_evaluate_generations(self):
        rows = [{"id": "a", "generation": "葡萄柚茉莉香气清新", "keywords": ["葡萄柚", "茉莉"]}]
        metrics = evaluate_generations(rows, min_chars=2, max_chars=20)

        self.assertEqual(metrics[0]["length_ok"], 1)
        self.assertEqual(metrics[0]["keyword_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
