"""Test whether three other estimates protect their speakers during subtraction."""
from collections import defaultdict
import json

import numpy as np

from cancel_mask import reconstruct, spectrum
from compare import RATE, ROOT, measure, write_pcm
from compare_delays import OneSecondFilter
from compare_pipeline import score
from four_voice_audio import OUT, REPLAYS, SERIAL_CHECKS

METHODS = ('current', 'protect', 'matched')


def protect(tracks, selected):
    """Use only the four model estimates. Never consult clean tracks here."""
    if tracks.ndim != 2 or tracks.shape[0] != 4 or not 0 <= selected < 4:
        raise ValueError('Select one of four estimates')
    target = spectrum(tracks[selected])
    strongest = np.zeros_like(target.real)
    for i, track in enumerate(tracks):
        if i != selected:
            strongest = np.maximum(strongest, np.abs(spectrum(track)))
    # Keep the original subtraction wherever the target dominates. If another
    # speaker is twice as strong in this bin, subtract half as much here.
    gain = np.minimum(1.0, np.abs(target) / np.maximum(strongest, 1e-8))
    return reconstruct(target * gain, tracks.shape[1])


def outputs(mixture, tracks, selected):
    target = tracks[selected]
    protected = protect(tracks, selected)
    # Offline control: subtract the same total energy, without choosing
    # which frequencies to protect. This needs the whole clip.
    ratio = np.linalg.norm(protected) / max(float(np.linalg.norm(target)), 1e-9)
    return {'current': mixture - 0.94 * target,
            'protect': mixture - 0.94 * protected,
            'matched': mixture - 0.94 * ratio * target}


def overlap(voices):
    hop = RATE // 50
    power = np.mean(voices.reshape(4, -1, hop) ** 2, axis=2)
    active = power > 0.01 * power.mean(axis=1, keepdims=True)
    return np.repeat(active.all(axis=0), hop)


def evaluate(parts, mixes, selected, mask=None):
    order = [selected] + [i for i in range(4) if i != selected] + [4]
    mask = slice(None) if mask is None else mask
    return {k: score(parts[order][:, mask], samples[mask]) for k, samples in mixes.items()}


def diagnose(parts, tracks, mask):
    """Measure shared speech in the estimates. Never use these labels for filtering."""
    voices = parts[:4, mask].astype('d')
    estimates = tracks[:, mask].astype('d')

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    similarity = np.abs(np.einsum('it,jt->ij', unit(estimates), unit(voices)))
    closest = [int(s.argmax()) + 1 if s.max() > 0 else None for s in similarity]
    return dict(closest=closest, similarities=similarity.round(4).tolist(),
                distinct=len(set(closest) - {None}),
                correct=sum(i == k for i, k in enumerate(closest, 1)))


def passing_choices(parts, mixes, mask):
    """Give each mute request its best choice of the four precomputed outputs."""
    result = {'current': [], 'protect': []}
    for i in range(4):
        for key in result:
            candidates = {j: mix[key] for j, mix in enumerate(mixes)}
            scores = evaluate(parts, candidates, i, mask)
            if any(s['passed'] for s in scores.values()):
                result[key].append(i + 1)
    return result


def summarize(rows):
    result = {}
    for name in METHODS:
        items = [r[name] for r in rows]
        target = [x['target_db'] for x in items if x['target_db'] is not None]
        worst = [max(x['other_db']) for x in items]
        result[name] = dict(
            tests=len(rows), passes=sum(s['passed'] for s in items),
            target_at_least_15db=sum(v >= 15 for v in target),
            others_over_3db=sum(v > 3 for v in worst),
            median_target_db=round(float(np.median(target)), 2) if target else None,
            median_worst_other_db=round(float(np.median(worst)), 2),
            median_error_db=round(float(np.median([x['error_db'] for x in items])), 2))
    result['new_passes'] = sum(r['protect']['passed'] and not r['current']['passed'] for r in rows)
    result['lost_passes'] = sum(r['current']['passed'] and not r['protect']['passed'] for r in rows)
    result['lower_error'] = sum(r['protect']['error_db'] < r['current']['error_db'] for r in rows)
    return result


def load(name):
    with np.load(OUT / f'{name}.npz', allow_pickle=False) as data:
        return data['parts'], data['mixture'], data['tracks'], data['times']


def time_summary(values):
    return dict(blocks=len(values), mean_ms=round(float(np.mean(values)), 2),
                p50_p95_max_ms=np.percentile(values, [50, 95, 100]).round(2).tolist(),
                over_40ms=int((np.array(values) > 40).sum()))


def main():
    groups = defaultdict(list)
    timings = []
    diagnostics = {}
    # Only time blocks after the helper starts returning verified speech.
    skip = OneSecondFilter.delay_blocks
    seconds = 0
    names = [f'M{i:02}' for i in range(16)] + [f'V{i:02}' for i in range(8)]
    for name in names:
        parts, mixture, tracks, times = load(name)
        timings.extend(times[skip:])
        simultaneous = overlap(parts[:4])
        if not simultaneous.any():
            raise ValueError(f'No simultaneous speech in {name}')
        seconds += simultaneous.sum() / RATE
        diagnostics[name] = diagnose(parts, tracks, simultaneous)
        choices = [outputs(mixture, tracks, selected) for selected in range(4)]
        diagnostics[name]['any_output_passes'] = passing_choices(parts, choices, simultaneous)
        for selected, mixes in enumerate(choices):
            for group, mask in [('simultaneous', simultaneous), ('whole', None)]:
                groups[group].append(dict(clip=name, selected=selected + 1,
                                          **evaluate(parts, mixes, selected, mask)))

    # Reproduce the original tests' target, time windows and input filter.
    prior = json.loads((ROOT / 'docs/results/pipeline.json').read_text())
    stadium = [r['case'] for r in prior['cases'] if r['case'].startswith('S')]
    for name in [*stadium, *REPLAYS]:
        parts, mixture, tracks, _ = load(name)
        mixes = outputs(mixture, tracks, 0)
        if name in stadium:
            metrics = evaluate(parts, mixes, 0)
        else:
            metrics = {k: score(parts[[0, 1, 4]], samples) for k, samples in mixes.items()}
        groups['stadium' if name in stadium else 'replays'].append(dict(
            clip=name, selected=1, filter='wide' if name in ('N06', 'N08') else 'legacy', **metrics))

    parts, mixture, tracks, _ = load('demo')
    demo = {}
    for name, samples in outputs(mixture, tracks, 2).items():
        write_pcm(OUT / f'{name}.wav', samples)
        demo[name] = measure(parts, samples)

    summary = {g: summarize(rows) for g, rows in groups.items()}
    diagnosis = dict(closest_to_expected=sum(x['correct'] for x in diagnostics.values()),
                     all_correct=sum(x['correct'] == 4 for x in diagnostics.values()),
                     any_output_passes={k: sum(len(x['any_output_passes'][k]) for x in diagnostics.values())
                                        for k in ('current', 'protect')},
                     distinct_histogram={i: sum(x['distinct'] == i for x in diagnostics.values())
                                         for i in range(5)})
    timing = time_summary(timings)
    check = dict(clips=SERIAL_CHECKS,
                 parallel=time_summary(np.concatenate([load(k)[3][skip:] for k in SERIAL_CHECKS])),
                 serial=time_summary(np.concatenate([
                     np.load(OUT / f'{k}-serial.npy', allow_pickle=False)[skip:] for k in SERIAL_CHECKS])))
    report = dict(summary=summary, simultaneous_seconds=round(float(seconds), 2),
                  startup_blocks_excluded=skip, parallel_ms_per_40ms=timing,
                  serial_check_ms_per_40ms=check, demo=demo, diagnosis=diagnosis,
                  per_clip_diagnosis=diagnostics, cases=groups)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(summary=summary, diagnosis=diagnosis, timing=timing, demo=demo), indent=2))


if __name__ == '__main__':
    main()
