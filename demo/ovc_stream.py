"""Stateful single-stream inference for 16-sample hops. No audio lookahead buffer."""
import time

import numpy as np
import torch
from torch.nn import functional as F


class Stream:
    @torch.inference_mode()
    def __init__(self, model, reference):
        self.model = model
        self.voice = model.enroll(reference[None])[0, 0]
        self.previous = reference.new_zeros(16)
        self.tail = reference.new_zeros(16)
        self.states = [reference.new_zeros(block.project.in_features) for block in model.blocks]
        self.history = [reference.new_zeros(3, block.conv.in_channels) for block in model.blocks]
        self.kernels = [block.conv.weight[:, 0].T.contiguous() for block in model.blocks]

    @torch.inference_mode()
    def step(self, audio):
        if audio.shape != (16,):
            raise ValueError('Expected one 16-sample hop')
        model = self.model
        frame = torch.cat((self.previous, audio))
        self.previous = audio.clone()
        encoded = F.linear(frame, model.encoder.weight[:, 0]).relu()
        x = model.input_layer(encoded)
        for i, block in enumerate(model.blocks):
            h = block.project.in_features
            y, z = block.expand(block.norm(x)).split((2*h, h))
            window = torch.cat((self.history[i], y[None]))
            self.history[i] = window[1:]
            local = (window * self.kernels[i]).sum(0) + block.conv.bias
            gate, candidate = F.silu(local).chunk(2)
            state = torch.lerp(self.states[i], candidate, gate.sigmoid())
            self.states[i] = state
            x = x + block.project(state * F.silu(z))
            if i == 7:
                x = x * self.voice
        decoded = (encoded * model.mask(x).sigmoid()) @ model.decoder.weight[:, 0]
        output = decoded[:16] + self.tail
        self.tail = decoded[16:]
        return output


def benchmark(model, mix, reference):
    """Discard five warmups. Compare 1,000 timed hops with full-clip inference."""
    stream = Stream(model, reference)
    result, times = [], []
    for frame in mix[:1005*16].split(16):
        start = time.perf_counter_ns()
        result.append(stream.step(frame))
        times.append((time.perf_counter_ns() - start) / 1e6)
    # The first output precedes sample zero because of the encoder padding.
    with torch.inference_mode():
        full = model(mix[None, :1005*16], reference[None])[0]
    error = (torch.cat(result[1:]) - full[:-16]).abs().max().item()
    if error > 1e-4:
        raise ValueError(f'Stream mismatch {error}')
    return {'hops': len(times) - 5, 'median_ms_per_1ms': round(float(np.median(times[5:])), 4),
            'p95_ms_per_1ms': round(float(np.percentile(times[5:], 95)), 4),
            'max_sample_difference': error, 'threads': torch.get_num_threads()}
