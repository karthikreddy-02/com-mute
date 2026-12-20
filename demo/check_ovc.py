import sys
import time
import unittest

import torch

from ovc_stream import Stream
from ovc_net import Cancellation, scan, threshold_sdr


class OVCTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6)

    def test_scan(self):
        for length in (1, 2, 3, 32, 129):
            gate = torch.rand(2, length, 16, requires_grad=True)
            candidate = torch.randn_like(gate, requires_grad=True)
            states = []
            h = 0
            for a, b in zip(gate.unbind(1), candidate.unbind(1)):
                h = (1 - a) * h + a * b
                states.append(h)
            expected = torch.stack(states, 1)
            weights = torch.randn_like(expected)
            gradients = torch.autograd.grad((expected * weights).sum(), (gate, candidate))
            for device in (['cpu', 'mps'] if torch.backends.mps.is_available() else ['cpu']):
                actual = scan(gate.to(device), candidate.to(device)).cpu()
                torch.testing.assert_close(actual, expected)
                derivatives = torch.autograd.grad((actual * weights).sum(), (gate, candidate))
                torch.testing.assert_close(derivatives, gradients)

    def test_threshold(self):
        mix = torch.ones(2, 100)
        wanted = mix.clone()
        wanted[1].zero_()
        # Perfect active gives -30 dB, inactive gives 10 log10(100 * 0.01) = 0.
        self.assertAlmostEqual(threshold_sdr(wanted, wanted, mix).item(), -15, places=4)
        self.assertGreater(threshold_sdr(mix, wanted, mix), -15)

    def test_stream_and_flush(self):
        model = Cancellation().eval()
        mix, ref = torch.randn(512), torch.randn(800)
        stream = Stream(model, ref)
        hops = [stream.step(x) for x in mix.split(16)]
        hops.append(stream.step(torch.zeros(16)))
        with torch.no_grad():
            expected = model(mix[None], ref[None])[0]
        torch.testing.assert_close(torch.cat(hops[1:]), expected, atol=2e-5, rtol=2e-5)

    def test_future_audio(self):
        model = Cancellation().eval()
        mix = torch.randn(1, 1297)
        with torch.no_grad():
            voice = model.enroll(torch.randn(1, 800))
            full = model.suppress(mix, voice)
            short = model.suppress(mix[:, :640], voice)
        self.assertEqual(full.shape, mix.shape)
        torch.testing.assert_close(full[:, :624], short[:, :624], atol=2e-5, rtol=2e-5)


def benchmark():
    model = Cancellation().to('mps')
    x = torch.randn(8, 48000, device='mps') * 0.05
    y = torch.randn(8, 32000, device='mps') * 0.05
    for i in range(3):
        start = time.perf_counter()
        model.zero_grad()
        loss = threshold_sdr(model(x, y), x, x)
        loss.backward()
        print(i, loss.item(), time.perf_counter() - start, torch.mps.driver_allocated_memory(), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    if '--bench' in sys.argv:
        sys.argv.remove('--bench')
        unittest.main(exit=False)
        benchmark()
    else:
        unittest.main()
