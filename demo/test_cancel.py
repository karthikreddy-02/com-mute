"""Small CPU checks. No downloads, model weights, or browser session required."""
import unittest

import numpy as np
from cancel_mask import Mask, STEP, identity_scores, spectrum, reconstruct
from evaluate_cancel import score, subtract_with_scores


class CancelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(2).normal(0, 0.04, size=3 * STEP + 17).astype('f')
        self.scores = np.ones(4)

    def test_reconstruction_preserves_edges(self):
        result = reconstruct(spectrum(self.x), len(self.x))
        np.testing.assert_allclose(result, self.x, atol=1e-6)

    def test_fit_learns_wanted_audio(self):
        model = Mask()
        with self.assertRaises(ValueError):
            model.finish()
        # This invented target cannot be recovered by subtracting 94% of x.
        model.fit_one(self.x, self.x, self.scores, self.x * 0.65)
        model.finish()
        result = model.predict(self.x, self.x, self.scores)
        np.testing.assert_allclose(result, self.x * 0.65, atol=1e-6)

    def test_silence_and_absent_target(self):
        model = Mask()
        zero = np.zeros_like(self.x)
        model.fit_one(self.x, zero, self.scores, self.x)
        model.finish()
        np.testing.assert_array_equal(model.predict(zero, zero, self.scores), zero)
        output = model.predict(self.x, zero, self.scores)
        np.testing.assert_allclose(output, self.x, atol=1e-6)
        result = score(np.stack([self.x, zero, zero, zero, zero]), output)
        self.assertIsNone(result['target_gain_db'])
        self.assertLess(result['relative_error_db'], -100)

    def test_identity_check_respects_lookahead(self):
        class Probe:
            def identity(self, segment):
                return np.array([segment[-1]])
        for future in [0, STEP * 2]:
            x = self.x.copy()
            y = self.x.copy()
            y[STEP + future:] = 7
            a = identity_scores(Probe(), self.x, x, future)
            b = identity_scores(Probe(), self.x, y, future)
            np.testing.assert_equal(a[:2], b[:2])
            self.assertNotEqual(a[2], b[2])

    def test_matched_subtraction_respects_identity_and_partial_final_block(self):
        scores = np.array([1.0, 0.0, 1.0, 0.0])
        x = np.full_like(self.x, 0.2)
        result = subtract_with_scores(x, x, x, scores)
        np.testing.assert_allclose(result[:STEP], 0.06 * x[:STEP], atol=1e-6)
        np.testing.assert_allclose(result[STEP+128:2*STEP], 0.812 * x[STEP+128:2*STEP], atol=1e-6)
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(np.isfinite(result).all())


if __name__ == '__main__':
    unittest.main()
