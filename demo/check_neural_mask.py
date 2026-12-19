import unittest

import torch

from neural_mask import BINS, VOICE, SpeakerMask, prior


class MaskTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)
        self.mix = torch.randn(2, 12, BINS, dtype=torch.complex64)
        self.voice = torch.randn(2, VOICE)
        self.raw = torch.randn_like(self.mix)

    def test_projection(self):
        x = torch.tensor([10, 10, 10, 10, 0], dtype=torch.complex64)
        target = torch.tensor([8, 6, 3, 1, 0])
        torch.testing.assert_close(prior(x, target), torch.tensor([.2, .4, .7, .9, 1.]))

    def test_causal_mask(self):
        for guided in (True, False):
            net = SpeakerMask(guided).eval()
            mask = net(self.mix, self.voice, self.raw)
            self.assertEqual(mask.shape, self.mix.shape)
            self.assertTrue(((mask >= 0) & (mask <= 1)).all())
            prefix = net(self.mix[:, :6], self.voice, self.raw[:, :6])
            torch.testing.assert_close(prefix, mask[:, :6])
            changed = net(self.mix, self.voice.flip(0), self.raw)
            self.assertFalse(torch.allclose(mask, changed))

    def test_direct_never_uses_separator(self):
        net = SpeakerMask()
        torch.testing.assert_close(net(self.mix, self.voice), net(self.mix, self.voice, self.raw))


if __name__ == '__main__':
    unittest.main()
