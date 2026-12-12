"""human_check 的纯逻辑测试（不开窗口、不读 MNIST）。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import human_check as hc


def fake_pool(n: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 784), dtype=np.uint8), rng.integers(0, 10, n)


class ParseAnswerTest(unittest.TestCase):
    def test_accepts_four_digits(self):
        self.assertEqual(hc.parse_answer("1234"), "1234")

    def test_strips_surrounding_spaces(self):
        self.assertEqual(hc.parse_answer(" 0420 "), "0420")

    def test_rejects_wrong_length(self):
        self.assertIsNone(hc.parse_answer("123"))
        self.assertIsNone(hc.parse_answer("12345"))

    def test_rejects_non_charset(self):
        self.assertIsNone(hc.parse_answer("12!4"))
        self.assertIsNone(hc.parse_answer(""))

    def test_respects_custom_length(self):
        self.assertEqual(hc.parse_answer("123", length=3), "123")


class JudgeTest(unittest.TestCase):
    def test_exact_match(self):
        self.assertTrue(hc.judge("1234", "1234"))

    def test_one_position_wrong_is_wrong(self):
        self.assertFalse(hc.judge("1235", "1234"))

    def test_none_is_wrong(self):
        self.assertFalse(hc.judge(None, "1234"))


class ScoreboardTest(unittest.TestCase):
    def test_empty(self):
        board = hc.Scoreboard()
        self.assertEqual(board.total, 0)
        self.assertEqual(board.word_accuracy(), 0.0)
        self.assertEqual(board.char_accuracy(), 0.0)

    def test_all_correct(self):
        board = hc.Scoreboard()
        board.record("1234", "1234")
        board.record("5678", "5678")
        self.assertEqual(board.word_accuracy(), 1.0)
        self.assertEqual(board.char_accuracy(), 1.0)

    def test_partial_credit_counts_per_position(self):
        board = hc.Scoreboard()
        board.record("1234", "1294")  # 错 1 位
        self.assertEqual(board.word_accuracy(), 0.0)
        self.assertAlmostEqual(board.char_accuracy(), 0.75)

    def test_mixed(self):
        board = hc.Scoreboard()
        board.record("1234", "1234")
        board.record("1234", "1294")
        self.assertAlmostEqual(board.word_accuracy(), 0.5)
        self.assertAlmostEqual(board.char_accuracy(), 0.875)

    def test_mistakes_lists_only_wrong_rows(self):
        board = hc.Scoreboard()
        board.record("1234", "1234")
        board.record("5678", "5698")
        self.assertEqual(board.mistakes(), [("5678", "5698")])

    def test_summary_keys(self):
        board = hc.Scoreboard()
        board.record("1234", "1234")
        summary = board.summary()
        self.assertEqual(summary["题目数"], 1)
        self.assertEqual(summary["答对"], 1)


class MakeQuestionTest(unittest.TestCase):
    def test_shape_and_truth(self):
        x_pool, y_pool = fake_pool()
        image, truth = hc.make_question(x_pool, y_pool, np.random.default_rng(0))
        self.assertEqual(image.shape, (32, 120))
        self.assertEqual(image.dtype, np.float32)
        self.assertTrue(0.0 <= image.min() and image.max() <= 1.0)
        self.assertEqual(len(truth), 4)
        self.assertTrue(all(c in hc.CHARSET for c in truth))

    def test_same_seed_same_question(self):
        x_pool, y_pool = fake_pool()
        image_a, truth_a = hc.make_question(x_pool, y_pool, np.random.default_rng(7))
        image_b, truth_b = hc.make_question(x_pool, y_pool, np.random.default_rng(7))
        np.testing.assert_array_equal(image_a, image_b)
        self.assertEqual(truth_a, truth_b)


if __name__ == "__main__":
    unittest.main()
