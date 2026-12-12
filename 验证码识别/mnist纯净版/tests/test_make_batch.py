"""CreatImage.make_batch 的契约测试。

这里锁的是"接口的形状与可复现性"，不是图像质量——质量只能靠人眼看。
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from CreatImage import make_batch


def fake_pool(n: int = 60, seed: int = 0, glyph: int = 28):
    rng = np.random.default_rng(seed)
    return (
        rng.integers(0, 256, (n, glyph * glyph), dtype=np.uint8),
        rng.integers(0, 10, n),
    )


class MakeBatchTest(unittest.TestCase):
    def test_shape_dtype_range(self):
        x_pool, y_pool = fake_pool()
        images, labels = make_batch(x_pool, y_pool, batch=8, rng=np.random.default_rng(0))
        self.assertEqual(images.shape, (8, 1, 32, 120))
        self.assertEqual(images.dtype, np.float32)
        self.assertGreaterEqual(float(images.min()), 0.0)
        self.assertLessEqual(float(images.max()), 1.0)
        self.assertEqual(labels.shape, (8, 4))
        self.assertEqual(labels.dtype, np.int64)

    def test_labels_are_single_digits(self):
        x_pool, y_pool = fake_pool()
        _, labels = make_batch(x_pool, y_pool, batch=16, rng=np.random.default_rng(1))
        self.assertTrue(((labels >= 0) & (labels <= 9)).all())

    def test_same_seed_reproduces_pixels(self):
        x_pool, y_pool = fake_pool()
        first, first_labels = make_batch(x_pool, y_pool, batch=4, rng=np.random.default_rng(3))
        second, second_labels = make_batch(x_pool, y_pool, batch=4, rng=np.random.default_rng(3))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_labels, second_labels)

    def test_different_seed_changes_pixels(self):
        x_pool, y_pool = fake_pool()
        first, _ = make_batch(x_pool, y_pool, batch=4, rng=np.random.default_rng(1))
        second, _ = make_batch(x_pool, y_pool, batch=4, rng=np.random.default_rng(2))
        self.assertFalse(np.array_equal(first, second))

    def test_custom_canvas_size(self):
        x_pool, y_pool = fake_pool(glyph=32)
        images, _ = make_batch(
            x_pool, y_pool, batch=2, canvas_h=40, glyph=32, rng=np.random.default_rng(0)
        )
        self.assertEqual(images.shape, (2, 1, 40, 136))


if __name__ == "__main__":
    unittest.main()
