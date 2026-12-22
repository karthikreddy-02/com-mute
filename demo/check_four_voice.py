"""Offline checks for the four-speaker comparison. No model files required."""
import unittest

import numpy as np

from compare import RATE
from four_voice import diagnose, evaluate, outputs, overlap, passing_choices, protect


class FourVoices(unittest.TestCase):
    def setUp(self):
        self.voices = np.random.default_rng(7).normal(0, .03, (4, RATE)).astype('f')

    def test_only_target(self):
        tracks = self.voices.copy()
        tracks[[0, 1, 3]] = 0
        np.testing.assert_allclose(protect(tracks, 2), tracks[2], atol=1e-7)

    def test_absent_target(self):
        self.voices[1] = 0
        mixture = self.voices.sum(0)
        for result in outputs(mixture, self.voices, 1).values():
            np.testing.assert_array_equal(result, mixture)

    def test_dominant_rival_halves_subtraction(self):
        tracks = np.stack([self.voices[0] * gain for gain in (1, .5, 2, .25)])
        np.testing.assert_allclose(protect(tracks, 0), tracks[0] / 2, atol=1e-7)

    def test_order_and_energy(self):
        mix = self.voices.sum(0)
        result = outputs(mix, self.voices, 3)
        reordered = outputs(mix, self.voices[[3, 0, 2, 1]], 0)
        for key in result:
            np.testing.assert_array_equal(result[key], reordered[key])
        self.assertAlmostEqual(np.linalg.norm(mix - result['protect']),
                               np.linalg.norm(mix - result['matched']), places=5)

    def test_all_four_required(self):
        voices = np.ones((4, 6, RATE // 50), 'f')
        for i in range(4):
            voices[i, i] = 0
        mask = overlap(voices.reshape(4, -1)).reshape(6, -1)
        self.assertFalse(mask[:4].any())
        self.assertTrue(mask[4:].all())

    def test_duplicate_and_silent_estimates(self):
        estimates = self.voices[[0, 0, 2, 3]].copy()
        estimates[2] = 0
        result = diagnose(self.voices, estimates, slice(None))
        self.assertEqual(result['closest'], [1, 1, None, 4])
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['distinct'], 2)

    def test_reassignment_counts_each_possible_mute_once(self):
        parts = np.vstack([self.voices, np.full(RATE, .01, 'f')])
        original = parts.sum(0)
        options = [{'current': original - parts[i], 'protect': original - parts[1]}
                   for i in (3, 2, 3, 0)]
        self.assertEqual(passing_choices(parts, options, slice(None)),
                         {'current': [1, 3, 4], 'protect': [2]})

    def test_metric_uses_selected_voice_and_checks_every_other_voice(self):
        parts = np.vstack([self.voices, np.full(RATE, .01, 'f')])
        for i in range(4):
            ideal = parts.sum(0) - parts[i]
            damaged = ideal - 0.5 * parts[(i + 1) % 4]
            metrics = evaluate(parts, {'ideal': ideal, 'damaged': damaged}, i)
            self.assertTrue(metrics['ideal']['passed'])
            self.assertFalse(metrics['damaged']['passed'])


if __name__ == '__main__':
    unittest.main()
