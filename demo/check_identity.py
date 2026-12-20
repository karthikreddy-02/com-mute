"""Optional offline checks. No browser, audio downloads or pretrained weights."""
import unittest
import numpy as np

from compare import BLOCK, RATE
from compare_pipeline import render
from identity_report import Replay, rival_check, stricter_check
from identity_trace import Trace
from test_conversion import Echo
from test_lookahead import FakeModels


class IdentityTests(unittest.TestCase):
    def test_require_a_strong_alternative_and_a_margin(self):
        target = np.array([0.01, 0.20, 0.41, 0.10, 0.25])
        other = np.array([0.25, 0.51, 0.44, -1, 0.54])
        gain = np.array([0.2, 1, 1, 0.58, 0.2])
        np.testing.assert_allclose(rival_check(target, other, gain), [0.2, 0.2, 1, 0.58, 0.2])
        np.testing.assert_array_equal(gain, [0.2, 1, 1, 0.58, 0.2])

    def test_alternatives_never_increase_the_original_gain(self):
        target = np.linspace(-1, 1, 1001)
        original = np.clip((target - 0.03) / 0.12, 0.2, 1)
        for candidate in (stricter_check(target), rival_check(target, 0.6, original)):
            self.assertTrue(np.all(candidate >= 0.2))
            self.assertTrue(np.all(candidate <= original))

    def test_replay_matches_helper_waveform_and_respects_decision_time(self):
        for mode in ('legacy', 'wide'):
            with self.subTest(mode=mode):
                models = FakeModels()
                models.separator = Echo()
                # Vary the identity score during the clip and across silence.
                models.identity = lambda x: np.array([1.0 if len(x) == 3 * RATE else float(x[-1])])
                ref = np.ones(3 * RATE, 'f')
                source = np.repeat(np.array([0.4, 0.1, 0, 0.5, 0.04], 'f'), 15 * BLOCK * 3)
                wide = mode == 'wide'
                processor = Trace(models, ref, wide, np.array([[0.0]]), np.array([[0.0]]))
                actual = render(processor, source, mode)[::3]
                replay = Replay(ref, source, None, np.stack(processor.raw), wide)
                original = np.array(processor.checks)[:replay.decisions, 3]
                self.assertEqual(replay.decisions, 38)
                self.assertGreater(max(original), min(original))
                np.testing.assert_array_equal(actual, replay.estimate(original))
                changed = original.copy()
                changed[5:] = 0.2
                altered = replay.estimate(changed)
                first = 5 * replay.step * BLOCK - replay.start // 3
                np.testing.assert_array_equal(actual[:first], altered[:first])
                self.assertGreater(np.max(np.abs(actual - altered)), 0.01)


if __name__ == '__main__':
    unittest.main()
