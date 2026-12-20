"""Trainable copy of VoxLock v2's five complex mask projections and fixed synthesis."""
import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F

from transfer_features import OUT, graph


def synthesize(frames, length):
    # Same overlap-add convention as VoiceFilter.estimate, including its frame scale.
    n = (frames.size(1) - 1) * 128 + 512
    sums = F.fold(frames.transpose(1, 2), (1, n), (1, 512), stride=(1, 128))
    return -sums[:, 0, 0, 384:384+length] / 3


class MaskHead(nn.Module):
    def __init__(self):
        super().__init__()
        model = graph()
        for item in model.graph.initializer:
            if item.name.startswith(('mk_w5_', 'mk_c5_')):
                tensor = torch.from_numpy(onnx.numpy_helper.to_array(item).copy())
                self.register_parameter(item.name, nn.Parameter(tensor))
            elif item.name in ('istft.br', 'istft.bi'):
                self.register_buffer(item.name.split('.')[1],
                                     torch.from_numpy(onnx.numpy_helper.to_array(item).copy()))

    def forward(self, features, spectrum):
        # The final projection in each band generates real/imaginary values and gates.
        masks = []
        start = 0
        for i in range(5):
            weight = getattr(self, f'mk_w5_{i}')
            bias = getattr(self, f'mk_c5_{i}')
            bands = weight.shape[0]
            projected = weight @ features[:, start:start+bands] + bias
            shape = (features.size(0), bands, 2, 2, weight.size(1)//4, features.size(-1))
            values, gates = projected.reshape(shape).unbind(2)
            masks.append((values * gates.sigmoid()).transpose(1, 2).flatten(2, 3))
            start += bands
        re, im = torch.cat(masks, 2).unbind(1)
        x, y = spectrum.chunk(2, 1)
        real = x * re - y * im
        imag = y * re + x * im
        return real.transpose(1, 2) @ self.br + imag.transpose(1, 2) @ self.bi

    def export(self, path):
        # Write a separate copy in the experiment folder. Preserve the production files.
        model = graph()
        changes = dict(self.named_parameters())
        for item in model.graph.initializer:
            if item.name in changes:
                values = changes.pop(item.name).detach().cpu().numpy()
                item.CopyFrom(onnx.numpy_helper.from_array(values, item.name))
        if changes:
            raise ValueError('Some projection weights were not exported')
        onnx.checker.check_model(model)
        onnx.save(model, path)


def batch(names):
    fields = ['features', 'spectrum', 'parts', 'frames']
    values = {key: [] for key in fields}
    for name in names:
        with np.load(OUT / f'{name}.npz') as data:
            for key in fields:
                values[key].append(data[key])
    return tuple(torch.from_numpy(np.stack(values[key])).float() for key in fields)
