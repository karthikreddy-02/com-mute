"""Adapt only VoxLock's final complex mask projections to the OVC objective."""
from copy import deepcopy
import json

import numpy as np
import torch

from ovc_net import threshold_sdr
from transfer_head import MaskHead, OUT, batch, synthesize


def load_split(prefix, count):
    names = [f'{prefix}{i:03}' for i in range(count)]
    people = set()
    for name in names:
        with np.load(OUT / f'{name}.npz') as data:
            people.update(data['readers'].tolist())
    return names, people


def objective(head, names):
    hidden, spectrum, parts, _ = batch(names)
    audio = parts.sum(1)
    removed = synthesize(head(hidden, spectrum), audio.size(-1))
    return threshold_sdr(audio - removed, parts[:, 1], audio)


@torch.no_grad()
def validate(head, names):
    return float(np.mean([objective(head, names[i:i+4]).item() for i in range(0, len(names), 4)]))


def train():
    torch.set_num_threads(2)
    rng = np.random.default_rng(2026)
    training, train_ids = load_split('train', 96)
    validation, valid_ids = load_split('valid', 16)
    if train_ids & valid_ids:
        raise ValueError('Validation speaker in training split')
    head = MaskHead()
    epochs = 8
    optimizer = torch.optim.AdamW(head.parameters(), lr=5e-4)
    baseline = validate(head, validation)
    history = [dict(epoch=0, validation_loss=baseline)]
    best, best_epoch, weights = float('inf'), None, None
    print('Pretrained validation loss', baseline, flush=True)
    for epoch in range(epochs):
        rng.shuffle(training)
        losses = []
        for i in range(0, len(training), 8):
            step = epoch * len(training) + i
            optimizer.param_groups[0]['lr'] = 5e-4 * (1 - step / (epochs * len(training)))
            optimizer.zero_grad(set_to_none=True)
            loss = objective(head, training[i:i+8])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val = validate(head, validation)
        history.append(dict(epoch=epoch + 1, training_loss=float(np.mean(losses)), validation_loss=val))
        print(history[-1], flush=True)
        if val < best:
            best, best_epoch, weights = val, epoch + 1, deepcopy(head.state_dict())
    # Compare the best fine-tuned epoch with the untouched baseline even if it lost.
    head.load_state_dict(weights)
    head.export(OUT / 'candidate.onnx')
    torch.save(weights, OUT / 'candidate.pt')
    details = dict(parameters=sum(p.numel() for p in head.parameters()), epoch=best_epoch,
                   train_ids=sorted(train_ids), valid_ids=sorted(valid_ids), history=history)
    (OUT / 'training.json').write_text(json.dumps(details, indent=2) + '\n')


if __name__ == '__main__':
    train()
