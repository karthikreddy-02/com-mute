"""Offline target suppression experiment. Run cancel_data.py first."""
import json

import numpy as np
import torch
from torch import nn

from cancel_data import CACHE
from cancel_mask import N, reconstruct, spectrum
from compare import Models, measure, write_pcm
from evaluate_cancel import load, score, ROLES

OUT = CACHE.parent / 'neural'
BINS = N // 2 + 1
VOICE = 192


def prior(mix, estimate):
    """Project the estimated remaining audio onto the mixture phase."""
    return (1 - (estimate * mix.conj()).real / (mix.abs().square() + 1e-7)).clamp(0, 1)


class SpeakerMask(nn.Module):
    def __init__(self, guided=False):
        super().__init__()
        self.guided = guided
        width = BINS + VOICE + (BINS if guided else 0)
        self.input_layer = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU())
        self.memory = nn.GRU(96, 64, batch_first=True)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.output_layer = nn.Linear(64, BINS)

    def forward(self, mix, speaker, estimate=None):
        # [batch, frames, 257] + repeated [batch, 1, 192] -> 449 features per frame.
        frames = mix.size(1)
        features = [torch.log1p(10 * mix.abs()), speaker[:, None, :].expand(-1, frames, -1) * VOICE**0.5]
        if self.guided:
            keep = prior(mix, estimate)
            features.append(keep)
        hidden, _ = self.memory(self.input_layer(torch.cat(features, dim=-1)))
        future = torch.ones(frames, frames, dtype=torch.bool, device=mix.device).triu(1)
        context, _ = self.attention(hidden, hidden, hidden, attn_mask=future, need_weights=False)
        logits = self.output_layer(hidden + context)
        if self.guided:
            logits = logits + torch.logit(keep, eps=0.02)
        return logits.sigmoid()


def inputs(data, models):
    mix = data['parts'].sum(axis=0)
    return (torch.from_numpy(spectrum(mix)), torch.from_numpy(models.identity(data['reference'])),
            torch.from_numpy(spectrum(data['raw'])))


def suppression_loss(mask, mix, wanted):
    """Measure residual target and damage to wanted audio independently per clip."""
    error = mask * mix - wanted
    target = mix - wanted
    dims = (1, 2)

    def projection(source):
        power = source.abs().square().sum(dims).clamp_min(1e-6)
        return (error * source.conj()).real.sum(dims) / power

    # A missing target has exactly zero projection. Increase the cost of edits then.
    absent = target.abs().sum(dims) == 0
    distortion = error.abs().sum(dims) / mix.abs().sum(dims).clamp_min(1e-6)
    leak = projection(target).abs()
    damage = projection(wanted).abs()
    return ((1 + 2 * absent) * distortion + 2 * leak + damage).mean()


def train(network, batch, selective=False, epochs=12):
    mix, speaker, raw, wanted = batch
    optimizer = torch.optim.Adam(network.parameters(), lr=0.002)
    for epoch in range(epochs):
        for idx in torch.randperm(len(mix)).split(8):
            mask = network(mix[idx], speaker[idx], raw[idx] if network.guided else None)
            # Complex error includes phase. Quiet bins cannot dominate the loss.
            if selective:
                loss = suppression_loss(mask, mix[idx], wanted[idx])
            else:
                loss = (mask * mix[idx] - wanted[idx]).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return network.eval()


@torch.no_grad()
def evaluate(data, models, networks, listen=False, absent_voice=None, out=OUT):
    mix, voice, raw = (x[None] for x in inputs(data, models))
    masks = {'projection': prior(mix, raw)}
    for name, network in networks.items():
        masks[name] = network(mix, voice, raw if network.guided else None)
    if absent_voice is not None:
        # Only the direct model can swap profiles without rerunning VoxLock.
        masks['direct_wrong_voice'] = networks['direct'](mix, absent_voice[None])
    parts = data['parts']
    outputs = {'original': parts.sum(axis=0), 'regular': data['baseline']}
    for name, mask in masks.items():
        outputs[name] = reconstruct((mask * mix)[0].numpy(), parts.shape[1])
    if listen:
        outputs['ideal'] = parts[[0, 1, 3, 4]].sum(axis=0)
        for name, samples in outputs.items():
            write_pcm(out / (name + '.wav'), samples)
        return {key: measure(parts, outputs[key]) for key in ('regular', *networks)}
    return {key: score(parts, samples) for key, samples in outputs.items()}


def summary(rows):
    result = {}
    for name in rows[0]['scores']:
        overlap = [r['scores'][name] for r in rows if r['role'] in ROLES[:4]]
        absent = [r['scores'][name] for r in rows if r['role'] == 'absent']
        def median(values):
            return round(float(np.median(values)), 2)
        result[name] = {
            'target_reduction_db': median([-r['target_gain_db'] for r in overlap]),
            'other_voice_loss_db': median([-g for r in overlap for g in r['others_gain_db']]),
            'relative_error_db': median([r['relative_error_db'] for r in overlap]),
            'absent_error_db': median([r['relative_error_db'] for r in absent]),
            'passes_of_12': sum(r['target_gain_db'] <= -15 and min(r['others_gain_db']) >= -3
                                for r in overlap),
        }
    return result


def main():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    models = Models()
    examples = [load(f'train{i:02}') for i in range(48)]
    rows = []
    for data in examples:
        wanted = data['parts'][[0, 1, 3, 4]].sum(axis=0)
        rows.append((*inputs(data, models), torch.from_numpy(spectrum(wanted))))
    batch = tuple(torch.stack(column) for column in zip(*rows))
    networks = {}
    for name in ('direct', 'guided'):
        print('Training', name, flush=True)
        network = train(SpeakerMask(guided=name == 'guided'), batch)
        torch.save(network.state_dict(), OUT / (name + '.pt'))
        networks[name] = network

    tests = [load(f'test{i:02}') for i in range(18)]
    def readers(items):
        return {str(person) for data in items for person in data['ids']}
    if readers(examples) & readers(tests):
        raise ValueError('Reader overlap between training and evaluation')
    results = []
    for i, data in enumerate(tests):
        other = next(item for item in tests if item['ids'][0] not in data['ids'])
        absent_voice = torch.from_numpy(models.identity(other['reference']))
        scores = evaluate(data, models, networks, absent_voice=absent_voice)
        results.append({'role': ROLES[i % 6], 'scores': scores})
    report = {'seed': 17, 'training_readers': sorted(readers(examples)),
              'test_readers': sorted(readers(tests)), 'medians': summary(results), 'cases': results}
    report['demo'] = evaluate(load('demo'), models, networks, listen=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['medians'], indent=2))


if __name__ == '__main__':
    main()
