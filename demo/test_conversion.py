"""Test the helper's sample clock without loading model weights or a browser."""
import unittest

import numpy as np

from compare import BLOCK, RATE, upsample
from compare_delays import MODES, compare
from host import HOP, WINDOW, AudioConverter, VoiceFilter, LookaheadFilter, OneSecondFilter
from test_lookahead import FakeModels


class Echo:
    """Return a known signal at the separator's normal overlap and scale."""

    def run(self, names, inputs):
        frames = np.zeros((1, BLOCK // HOP, WINDOW), 'f')
        frames[0, :, :HOP] = -3 * inputs['wav'][0, :BLOCK].reshape(-1, HOP)
        return frames, inputs['h'], inputs['c']


class ConversionTests(unittest.TestCase):
    def test_preserves_top_of_speech_band_and_rejects_folded_tones(self):
        def level(frequency):
            converter = AudioConverter(wide=True)
            tone = np.sin(np.arange(3 * BLOCK) * (2 * np.pi * frequency / 48000)).astype('f')
            # Whole cycles in each block. Ignore the initial filter transient.
            converter.to_model(tone)
            return np.linalg.norm(converter.to_model(tone)) / np.sqrt(BLOCK / 2)

        self.assertAlmostEqual(level(7600), 1.0, places=3)
        self.assertLess(level(8100), 0.001)

    def test_block_edges_match_continuous_conversion(self):
        converter = AudioConverter(wide=True)
        x = np.random.default_rng(17).normal(0, 0.05, 12 * BLOCK).astype('f')
        audio = np.concatenate([converter.to_model(b) for b in x.reshape(-1, 3 * BLOCK)])
        expected = np.convolve(x, converter.kernel)[:len(x):3]
        np.testing.assert_allclose(audio, expected, atol=1e-7)
        restored = np.concatenate([converter.to_browser(b) for b in audio.reshape(-1, BLOCK)])
        expanded = np.zeros_like(x)
        expanded[::3] = 3 * audio
        np.testing.assert_allclose(restored, np.convolve(expanded, converter.kernel)[:len(x)], atol=1e-7)
        self.assertEqual(restored.dtype, np.float32)

    def test_reported_lag_matches_impulse_across_blocks(self):
        for mode in (VoiceFilter, LookaheadFilter, OneSecondFilter):
            for wide in (False, True):
                models = FakeModels()
                models.separator = Echo()
                processor = mode(models, np.ones(3 * RATE, 'f'), wide=wide)
                processor.apply_gain = lambda voice: None
                delay = processor.delay_blocks * 3 * BLOCK
                self.assertEqual(processor.lag_48k - delay, 1920 if wide else 1212)
                signal = np.zeros(delay + 9 * BLOCK, 'f')
                position = 3 * BLOCK - 3
                signal[position] = 1
                result = np.concatenate([processor.estimate(b) for b in signal.reshape(-1, 3 * BLOCK)])
                self.assertEqual(np.argmax(np.abs(result)), position + processor.lag_48k)

    def test_no_wrap_or_state_change_after_invalid_input(self):
        converter = AudioConverter()
        for bad in (np.zeros(BLOCK, 'f'), np.full(3 * BLOCK, np.nan, 'f')):
            with self.assertRaises(ValueError):
                converter.to_model(bad)
        np.testing.assert_array_equal(converter.to_model(np.zeros(3 * BLOCK, 'f')), 0)
        with self.assertRaises(ValueError):
            converter.to_browser(np.ones(BLOCK - 1, 'f'))

    def test_direct_input_bypasses_only_rate_conversion(self):
        models = FakeModels()
        models.separator = Echo()
        ref = np.ones(3 * RATE, 'f')
        helper, direct = VoiceFilter(models, ref), VoiceFilter(models, ref)
        converter = AudioConverter()
        rng = np.random.default_rng(18)
        for _ in range(5):
            audio = rng.normal(0, 0.05, BLOCK * 3).astype('f')
            actual = helper.estimate(audio)
            voice = direct.separate(converter.to_model(audio))
            np.testing.assert_array_equal(actual, converter.to_browser(voice))
            np.testing.assert_array_equal(helper.selected, voice)
            self.assertEqual(helper.detected, direct.detected)

    def test_shared_offline_replay_matches_each_helper_through_silence(self):
        ref = np.ones(3 * RATE, 'f')
        models = FakeModels()
        models.separator = Echo()
        # Make the identity check sensitive to trailing silence.
        models.identity = lambda x: np.array([1.0 if x[-1] > 0.2 else 0.0])
        mix = np.repeat(np.array([0.4, 0, 0.8], 'f'), 15 * BLOCK)
        for name, result in compare(models, ref, mix[None], wide=True):
            with self.subTest(mode=name):
                helper = MODES[name](models, ref, wide=True)
                x = np.pad(upsample(mix), (0, (helper.delay_blocks + 2) * 3 * BLOCK))
                voice = np.concatenate([helper.estimate(b) for b in x.reshape(-1, 3 * BLOCK)])
                expected = mix - 0.94 * voice[helper.lag_48k:helper.lag_48k + 3 * len(mix):3]
                np.testing.assert_array_equal(result, expected)


if __name__ == '__main__':
    unittest.main()
