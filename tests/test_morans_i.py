import itertools
import unittest
import warnings
from pathlib import Path
from runpy import run_path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METRICS_PATHS = (
    "model/SENDAI/metrics.py",
    "quick_startup/SENDAI_Jr_demo/SENDAI/metrics.py",
    "quick_startup/SENDAI_demo/SENDAI/metrics.py",
)


def directed_reference(data):
    height, width = data.shape
    z = data.ravel() - data.ravel().mean()
    ss = np.sum(z**2)
    if ss < 1e-10:
        return 0.0
    terms = []
    for row in range(height):
        for col in range(width):
            for dr, dc in itertools.product((-1, 0, 1), repeat=2):
                if (dr or dc) and 0 <= row + dr < height and 0 <= col + dc < width:
                    terms.append(z[row * width + col] * z[(row + dr) * width + col + dc])
    return (height * width / len(terms)) * (sum(terms, 0.0) / ss)


class TestMoransI(unittest.TestCase):
    def test_accumulation_dtype_and_order_across_row_blocks(self):
        rng = np.random.default_rng(2026)
        for path, shape, dtype in itertools.product(
            METRICS_PATHS, ((1, 17), (17, 1), (33, 7), (65, 4)), (np.float32, np.float64)
        ):
            with self.subTest(path=path, shape=shape, dtype=dtype):
                original = rng.normal(size=shape).astype(dtype)
                data = original[:, ::-1]  # non-contiguous and reversed
                before = data.copy()
                morans = run_path(ROOT / path)["compute_morans_i"]
                expected = np.asarray(directed_reference(data))
                actual = np.asarray(morans(data))
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.tobytes(), expected.tobytes())
                np.testing.assert_array_equal(data, before)

    def test_constant_and_nonfinite_controls(self):
        for path in METRICS_PATHS:
            with self.subTest(path=path):
                morans = run_path(ROOT / path)["compute_morans_i"]
                self.assertEqual(morans(np.ones((33, 3), np.float32)), 0.0)
                invalid = np.array([[np.nan, 0.0], [1.0, 1.0]], dtype=np.float64)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    self.assertTrue(np.isnan(morans(invalid)))


if __name__ == "__main__":
    unittest.main()
