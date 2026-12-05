"""数据装配的测试：形状、可复现性、训练流。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data


class PoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x_train, cls.y_train = data.load_pool("train")
        cls.x_test, cls.y_test = data.load_pool("test")

    def test_shapes(self):
        self.assertEqual(self.x_train.shape, (60000, 784))
        self.assertEqual(self.x_test.shape, (10000, 784))
        self.assertEqual(self.y_train.shape, (60000,))
        self.assertEqual(self.y_test.shape, (10000,))

    def test_pixels_stay_raw(self):
        # 归一化发生在模型输入前，而不是数据池里
        self.assertEqual(int(self.x_train.max()), 255)


class FixedSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = data.load_pool("train")

    def test_shapes_and_dtype(self):
        images, labels = data.make_fixed(self.x[:50], self.y[:50], 8, seed=0)
        self.assertEqual(images.shape, (8, 1, 32, 120))
        self.assertEqual(images.dtype, np.float32)
        self.assertEqual(labels.shape, (8, 4))

    def test_same_seed_same_samples(self):
        first, first_labels = data.make_fixed(self.x[:50], self.y[:50], 8, seed=3)
        second, second_labels = data.make_fixed(self.x[:50], self.y[:50], 8, seed=3)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_labels, second_labels)

    def test_different_seed_differs(self):
        first, _ = data.make_fixed(self.x[:50], self.y[:50], 8, seed=1)
        second, _ = data.make_fixed(self.x[:50], self.y[:50], 8, seed=2)
        self.assertFalse(np.array_equal(first, second))


class BatchStreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = data.load_pool("train")

    def test_yields_requested_batch(self):
        stream = data.batch_stream(self.x[:50], self.y[:50], batch_size=16, seed=0)
        images, labels = next(stream)
        self.assertEqual(images.shape, (16, 1, 32, 120))
        self.assertEqual(labels.shape, (16, 4))

    def test_batches_keep_coming(self):
        stream = data.batch_stream(self.x[:50], self.y[:50], batch_size=16, seed=0)
        for _ in range(3):
            images, _ = next(stream)
            self.assertEqual(images.shape[0], 16)


if __name__ == "__main__":
    unittest.main()
