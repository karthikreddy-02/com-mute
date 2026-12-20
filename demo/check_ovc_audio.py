import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

import numpy as np

from evaluate_ovc import metrics, overlap_samples
from ovc_audio import LENGTH, make_set, mixture


class MixtureTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(53)
        pool = {key: [rng.normal(size=LENGTH).astype('f') for _ in range(4)]
                for key in ('a', 'b', 'c')}
        self.data = pool, [rng.normal(size=LENGTH).astype('f')]

    def test_two_selections(self):
        ref, parts, ids, other_ref = mixture(self.data, np.random.default_rng(2), 'F', True)
        self.assertNotEqual(*ids)
        self.assertLess(abs(np.corrcoef(ref, parts[0])[0, 1]), .05)
        self.assertLess(abs(np.corrcoef(other_ref, parts[1])[0, 1]), .05)
        original = mixture(self.data, np.random.default_rng(2), 'F')
        np.testing.assert_array_equal(original[1], parts)
        snr = 20 * np.log10(np.std(parts[0]+parts[1]) / np.std(parts[2]))
        self.assertTrue(10 <= snr <= 20)

    def test_full_corpus_layout(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for speaker in self.data[0]:
                folder = root / 'LibriSpeech' / 'train-clean-360' / speaker / '123'
                folder.mkdir(parents=True)
                for i, x in enumerate(self.data[0][speaker]):
                    sf.write(folder / f'{i}.flac', x * .1, 16000)
            folder = root / 'wham_noise' / 'tr'
            folder.mkdir(parents=True)
            sf.write(folder / 'noise.wav', self.data[1][0] * .1, 16000)
            data = make_set(True, root)
            self.assertEqual(set(data[0]), set(self.data[0]))
            self.assertEqual(mixture(data, np.random.default_rng(5))[1].shape, (3, LENGTH))

    def test_missing_speakers(self):
        rng = np.random.default_rng(26)
        _, parts, _ = mixture(self.data, rng, 'D')
        self.assertFalse(parts[0].any())
        self.assertTrue(parts[1].any())
        self.assertIsNone(metrics(parts, parts.sum(0))['target_reduction'])

    def test_only_overlapping_windows(self):
        parts = np.ones((3, 960), dtype='f')
        parts[0, :320] = 0
        parts[1, -320:] = 0
        mask = overlap_samples(parts)
        np.testing.assert_array_equal(mask, np.repeat([False, True, False], 320))

    def test_global_attenuation(self):
        _, parts, _ = mixture(self.data, np.random.default_rng(18), 'F')
        result = metrics(parts, parts.sum(0) * 0.5)
        self.assertAlmostEqual(result['target_reduction'], 6.0206, places=3)
        self.assertAlmostEqual(result['other_loss'], 6.0206, places=3)
        result = metrics(parts, parts[1])
        self.assertGreater(result['target_reduction'], 80.)
        self.assertAlmostEqual(result['other_loss'], 0., places=3)


if __name__ == '__main__':
    unittest.main()
