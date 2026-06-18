import unittest

from src.exp2_2_sft.data import load_copywriting_records, multiscene_records, multitask_records, to_sft_record
from src.exp2_2_sft.evaluate import deterministic_copywriting, eval_prompts
from src.exp2_2_sft.main import build_accelerate_command
from src.exp2_2_sft.train import format_example, format_prompt


class Exp22Tests(unittest.TestCase):
    def test_to_sft_record_maps_basic_fields(self):
        row = to_sft_record({"instruction": "写文案", "input": "香水", "output": "很好闻"}, 0)
        self.assertEqual(row["instruction"], "写文案")
        self.assertEqual(row["output"], "很好闻")

    def test_load_copywriting_records_fallback(self):
        rows = load_copywriting_records({"SOURCE_DATASET_PATH": "__missing__"}, 2)
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["output"])

    def test_multiscene_records_cover_platforms(self):
        rows = multiscene_records()
        self.assertEqual({row["platform"] for row in rows}, {"微博", "天猫详情页", "小红书", "品牌官网"})

    def test_multitask_records_limits_size(self):
        rows = multitask_records(7)
        self.assertEqual(len(rows), 7)
        self.assertIn("task", rows[0])

    def test_format_prompt_and_example(self):
        row = {"instruction": "写文案", "input": "香水", "output": "很好闻"}
        self.assertTrue(format_prompt(row).endswith("助手："))
        self.assertIn("很好闻", format_example(row))

    def test_eval_prompts_have_keywords(self):
        self.assertTrue(eval_prompts()[0]["keywords"])
        self.assertIn("葡萄柚", deterministic_copywriting(eval_prompts()[0]))

    def test_build_accelerate_command(self):
        command = build_accelerate_command("configs/exp2_2.env", {"NUM_PROCESSES": "4", "BF16": "1"})
        self.assertEqual(command[:2], ["accelerate", "launch"])
        self.assertIn("src.exp2_2_sft.train", command)


if __name__ == "__main__":
    unittest.main()
