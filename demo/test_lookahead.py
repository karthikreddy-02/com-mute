"""Deterministic checks for the live helper's delayed identity decisions."""
from concurrent.futures import Future
import unittest

import numpy as np
from compare import RATE
from host import BLOCK, FUTURE_BLOCKS, LAG_48K, STEP_BLOCKS, LookaheadFilter, VoiceFilter


class Inline:
    def submit(self, function, *args):
        result = Future()
        result.set_result(function(*args))
        return result


class FakeModels:
    checker = Inline()
    separator = None

    def __init__(self):
        self.encoder = self
        self.windows = []

    def run(self, names, inputs):
        return []

    def identity(self, samples):
        if len(samples) < 3 * RATE:
            self.windows.append(samples.copy())
        return np.array([1.0])


class LookaheadTests(unittest.TestCase):
    def test_pause_starts_fresh_checks_without_losing_enrollment(self):
        models = FakeModels()
        processor = VoiceFilter(models, np.ones(RATE * 3, dtype='f'))
        target = processor.target
        for _ in range(16):
            processor.protect_other_sounds(np.ones(BLOCK, 'f'))
        processor.h.fill(1)
        processor.c.fill(1)
        processor.quiet_blocks = STEP_BLOCKS - 1
        for _ in range(10):
            output = processor.estimate(np.zeros(3 * BLOCK, 'f'))
            np.testing.assert_array_equal(output, 0)
        self.assertIs(processor.target, target)
        self.assertIsNone(processor.pending)
        self.assertEqual(processor.blocks, 0)
        for state in (processor.h, processor.c, processor.recent):
            np.testing.assert_array_equal(state, 0)
        processor.quiet_blocks = 0
        for _ in range(16):
            processor.protect_other_sounds(np.full(BLOCK, 2, 'f'))
        np.testing.assert_array_equal(models.windows[-1], np.full(BLOCK * 16, 2, 'f'))

    def test_clip_change_keeps_lookahead_audio_aligned(self):
        processor = LookaheadFilter(FakeModels(), np.ones(RATE * 3, dtype='f'))
        for i in range(1, 42):
            if i == 20:
                processor.reset_context()
                self.assertFalse(processor.history)
            voice = np.full(BLOCK, i, 'f')
            processor.protect_other_sounds(voice)
            np.testing.assert_array_equal(voice, max(0, i - FUTURE_BLOCKS))

    def test_delayed_blocks_use_correct_identity_window(self):
        models = FakeModels()
        processor = LookaheadFilter(models, np.ones(RATE * 3, dtype='f'))
        for i in range(1, 81):
            voice = np.full(BLOCK, i, 'f')
            processor.protect_other_sounds(voice)
            np.testing.assert_array_equal(voice, max(0, i - 16))
            self.assertLessEqual(len(processor.waiting), 16)
            self.assertLessEqual(len(processor.history), 24)
        self.assertEqual(len(models.windows), 9)
        for index, window in enumerate(models.windows):
            last = 16 + index * 8
            expected = np.repeat(np.arange(max(1, last - 23), last + 1), BLOCK)
            np.testing.assert_array_equal(window, expected)
        self.assertEqual(FUTURE_BLOCKS * 3 * BLOCK + LAG_48K, 31932)

    def test_silence_is_safe_and_missing_match_preserves_other_speaker(self):
        models = FakeModels()
        processor = LookaheadFilter(models, np.ones(RATE * 3, dtype='f'))
        self.assertEqual(processor.check_identity(np.zeros(BLOCK)), 0.2)
        models.identity = lambda samples: np.array([0.0])
        for i in range(17):
            voice = np.ones(BLOCK, 'f')
            processor.protect_other_sounds(voice)
        np.testing.assert_allclose(voice[128:], 0.2)

    def test_slow_verification_does_not_block_or_apply_stale_scores(self):
        models = FakeModels()
        checks = []

        class Deferred:
            def submit(self, *args):
                task = Future()
                checks.append(task)
                return task

        models.checker = Deferred()
        processor = LookaheadFilter(models, np.ones(RATE * 3, dtype='f'))
        for _ in range(24):
            voice = np.ones(BLOCK, 'f')
            processor.protect_other_sounds(voice)
        self.assertTrue(checks[0].cancelled())
        np.testing.assert_allclose(voice[128:], 0.2)
        checks[1].set_result(1.0)
        voice = np.ones(BLOCK, 'f')
        processor.protect_other_sounds(voice)
        np.testing.assert_allclose(voice[128:], 1.0)


if __name__ == '__main__':
    unittest.main()
