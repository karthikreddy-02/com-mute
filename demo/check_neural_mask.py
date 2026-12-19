import unittest

import torch

from train_paired import selection_results
from neural_mask import BINS, VOICE, SpeakerMask, prior, suppression_loss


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

    def test_loss_rejects_global_mute_and_passthrough(self):
        mix = torch.tensor([[[1., 1.]]], dtype=torch.complex64)
        keep = torch.tensor([[[0., 1.]]])
        wanted = mix * keep
        self.assertEqual(suppression_loss(keep, mix, wanted), 0)
        for mask in (torch.zeros_like(keep), torch.ones_like(keep)):
            self.assertGreater(suppression_loss(mask, mix, wanted), 0)

    def test_absent_and_silence(self):
        mask = torch.ones_like(self.mix.real, requires_grad=True)
        for mix in (self.mix, torch.zeros_like(self.mix)):
            loss = suppression_loss(mask, mix, mix)
            self.assertEqual(loss, 0)
            loss.backward()
            self.assertTrue(torch.isfinite(mask.grad).all())
        self.assertGreater(suppression_loss(mask * 0, self.mix, self.mix), 0)

    def test_selecting_the_other_voice_changes_the_correct_mask(self):
        mix = torch.tensor([[[1., 1.]]], dtype=torch.complex64)
        mask = torch.tensor([[[0., 1.]]])
        self.assertEqual(suppression_loss(mask, mix, mask * mix), 0)
        self.assertGreater(suppression_loss(mask, mix, (1 - mask) * mix), 0)

    def test_swaps_exclude_wrong_profile_control(self):
        a = {'target_gain_db': -12, 'others_gain_db': [-1]}
        b = {'target_gain_db': -1, 'others_gain_db': [-12]}
        rows = [{'scores': {'guided': a, 'direct_wrong_voice': b}}]
        results = selection_results(rows, {0: {'guided': b}})
        self.assertEqual(list(results), ['guided'])
        self.assertEqual(results['guided']['both_directions_above_3db'], 0)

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
