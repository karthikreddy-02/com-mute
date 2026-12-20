"""Run the macOS one-hop CPU benchmark and validate its samples against PyTorch."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ovc_audio import OUT
from ovc_net import Cancellation


def export(model, embedding, samples):
    yield embedding
    yield model.encoder.weight
    yield torch.zeros(256)
    yield from model.input_layer.parameters()
    for block in model.blocks:
        yield from block.norm.parameters()
        yield from block.expand.parameters()
        yield block.conv.weight[:, 0].T
        yield block.conv.bias
        yield from block.project.parameters()
    yield from model.mask.parameters()
    yield model.decoder.weight[:, 0].T
    yield torch.zeros(32)
    yield samples


@torch.inference_mode()
def time_native(model, samples, ref):
    embedding = model.enroll(ref[None])
    x = samples[:1005*16]
    expected = model.suppress(x[None], embedding)[0, :-16].numpy()
    payload = b''.join(p.contiguous().numpy().tobytes() for p in export(model, embedding, x))
    source = Path(__file__).with_name('ovc_hop.cpp')
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'ovc_hop'
        subprocess.run(['clang++', '-std=c++17', '-O3', '-framework', 'Accelerate',
                        str(source), '-o', str(binary)], check=True)
        data = subprocess.check_output([str(binary)], input=payload)
    floats = np.frombuffer(data, dtype='f')
    output = floats[16:1005*16]
    times = floats[1005*16+5:]
    if len(times) != 1000:
        raise ValueError('Missing timing samples')
    np.testing.assert_allclose(output, expected, atol=1e-4, rtol=1e-4)
    return dict(median_ms_per_1ms=round(float(np.median(times)), 4),
                p95_ms_per_1ms=round(float(np.percentile(times, 95)), 4),
                max_sample_difference=float(np.max(np.abs(output - expected))),
                hops_over_1ms=int((times > 1).sum()), hops=len(times), threads=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(1)
    net = Cancellation().eval()
    folder = OUT / 'run-512'
    net.load_state_dict(torch.load(folder / f'step-{args.step}.pt', map_location='cpu', weights_only=True))
    with np.load(OUT / 'tests/F00.npz') as case:
        result = time_native(net, torch.from_numpy(case['parts'].sum(0)), torch.from_numpy(case['ref']))
    print(result)
    (folder / f'native-{args.step}.json').write_text(json.dumps(result, indent=2) + '\n')
