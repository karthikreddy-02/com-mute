"""Train the paper's small causal OVC design on dynamically mixed utterances."""
import argparse
import json
import time

import numpy as np
import torch

from ovc_audio import RATE, make_set, mixture, workdir
from ovc_net import Cancellation, threshold_sdr


def train(steps, device, resume, full_data=None):
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    rng = np.random.default_rng(2026)
    data = make_set(True, full_data)
    test_ids = set(make_set(False, full_data)[0])
    if set(data[0]) & test_ids:
        raise ValueError('Training and test speakers overlap')
    print('Training speakers:', {k: len(v) for k, v in data[0].items()}, flush=True)
    model = Cancellation().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    folder = workdir(full_data) / f'run-{steps}'
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / 'latest.pt'
    start = 0
    history = []
    if resume:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['random']
        start = saved['step']
        history = saved['history']
    losses = []
    before = time.perf_counter()
    for step in range(start, steps):
        optimizer.param_groups[0]['lr'] = 5e-4 * (1 - step / steps)
        samples = [mixture(data, rng) for _ in range(8)]
        ref = np.stack([s[0][:2*RATE] for s in samples])
        sources = np.stack([s[1] for s in samples])
        audio = torch.from_numpy(sources.sum(1)).to(device)
        wanted = torch.from_numpy(sources[:, 1].copy()).to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(audio, torch.from_numpy(ref).to(device))
        loss = threshold_sdr(prediction, wanted, audio)
        loss.backward()
        value = loss.item()
        if not np.isfinite(value):
            raise ValueError(f'Nonfinite loss at update {step}')
        optimizer.step()
        losses.append(value)
        done = step + 1
        if done % (32 if steps < 10000 else 1000) == 0 or done == steps:
            row = dict(step=done, mean_loss=round(float(np.mean(losses)), 5),
                       seconds_per_step=round((time.perf_counter() - before) / len(losses), 4))
            history.append(row)
            print(json.dumps(row), flush=True)
            state = dict(step=done, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         random=rng.bit_generator.state, history=history)
            torch.save(state, path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            if done in (32, steps // 2, steps):
                torch.save(model.state_dict(), folder / f'step-{done}.pt')
            losses = []
            before = time.perf_counter()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-data', help='Folder with unpacked LibriSpeech and wham_noise')
    parser.add_argument('--steps', default=512, type=int)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    train(args.steps, args.device, args.resume, args.full_data)
