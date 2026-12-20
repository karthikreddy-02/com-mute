"""Verify mask reconstruction and compare exported models with the original runtime."""
import unittest

import numpy as np
import torch

from transfer_features import GRAPH, OUT, ENROLL, session
from transfer_head import MaskHead, batch, synthesize
from train_transfer import objective


def replay(path, reference, mix):
    encoder = session(str(ENROLL))
    net = session(str(path))
    features = encoder.run(None, {'enroll': reference[None]})
    inputs = dict(zip(('enroll_n', 'k', 'v'), features))
    h = np.zeros((6, 32, 256), 'f')
    c = np.zeros_like(h)
    windows = np.pad(mix, (384, 640))
    output = np.zeros(len(windows), 'f')
    for start in range(0, len(mix)+640, 640):
        frames, h, c = net.run(None, dict(**inputs, wav=windows[None, start:start+1024], h=h, c=c))
        for i, frame in enumerate(frames[0]):
            pos = start + 128*i
            output[pos:pos+512] -= frame / 3
    return output[384:384+len(mix)]


class TransferTest(unittest.TestCase):
    def test_gradients(self):
        model = MaskHead()
        loss = objective(model, ['train000', 'train001'])
        loss.backward()
        self.assertEqual(len(list(model.parameters())), 10)
        for param in model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().max().item(), 0)

    def test_frame_alignment(self):
        frames = torch.zeros(1, 10, 512)
        frames[0, 3, 0] = -3
        frames[0, 0, 384] = -3
        result = synthesize(frames, 640)
        self.assertEqual(result.shape, (1, 640))
        self.assertEqual(result[0, 0], 2)
        self.assertEqual(result.abs().sum(), 2)

    @torch.no_grad()
    def test_exported_graph(self):
        x, s, parts, _ = batch(['valid000'])
        with np.load(OUT / 'valid000.npz') as data:
            ref = data['ref']
        model = MaskHead()
        mix = parts[0].sum(0).numpy()
        for path in (GRAPH, OUT / 'candidate.onnx'):
            if path != GRAPH:
                model.load_state_dict(torch.load(OUT / 'candidate.pt', weights_only=True))
            actual = synthesize(model(x, s), len(mix))[0].numpy()
            expected = replay(path, ref, mix)
            self.assertLess(np.max(np.abs(actual - expected)), 0.001)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
