"""Evaluate clean-speech recovery and independently measure which voice gets quieter."""
import argparse
import json

import numpy as np
import torch

from compare import measure, write_pcm
from evaluate_cancel import load, score
from ovc_audio import RATE, make_set, mixture, workdir
from ovc_net import Cancellation
from ovc_stream import benchmark


def energy(x):
    return float(np.sum(x*x, dtype=np.float64))


def db(ratio):
    return float(10 * np.log10(max(ratio, 1e-12)))


def metrics(parts, output):
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite output')
    target, clean, noise = parts
    active = bool(energy(target))
    # A simultaneous fit prevents the other voice from counting as leaked target energy.
    gains = np.linalg.lstsq(parts.T, output, rcond=None)[0]
    aligned = clean * (float(np.dot(clean, output)) / energy(clean))
    return {
        'sdr': db(energy(clean) / max(energy(output - clean), 1e-12)),
        'si_sdr': db(energy(aligned) / max(energy(output - aligned), 1e-12)),
        'target_reduction': -db(float(gains[0])**2) if active else None,
        'other_loss': -db(float(gains[1])**2),
    }


def overlap_samples(parts):
    # Restrict a second analysis to windows with energy from both clean speakers.
    speech = parts[:2].reshape(2, -1, RATE // 50)
    power = np.mean(speech**2, axis=-1)
    active = power > 0.01 * power.mean(axis=1, keepdims=True)
    return np.repeat(active.all(axis=0), RATE // 50)


def mean(seq):
    return round(float(np.mean(list(seq))), 3)


def median(seq):
    return round(float(np.median(list(seq))), 3)


def summarize(rows):
    summary = {}
    for group in ('F', 'D'):
        subset = [r for r in rows if r['condition'] == group]
        if not subset:
            continue
        summary[group] = {}
        for method in subset[0]['scores']:
            values = [r['scores'][method] for r in subset]
            result = {
                'mean_sdr': mean(v['sdr'] for v in values),
                'mean_sdr_improvement': mean(r['scores'][method]['sdr'] - r['scores']['input']['sdr']
                                             for r in subset),
                'mean_si_sdr': mean(v['si_sdr'] for v in values),
                'median_other_loss': median(v['other_loss'] for v in values),
            }
            if group == 'F':
                result.update(median_target_reduction=median(v['target_reduction'] for v in values),
                              passes=sum(v['target_reduction'] >= 15 and v['other_loss'] <= 3 for v in values))
            summary[group][method] = result
    return summary


@torch.inference_mode()
def predict(model, audio, ref):
    x = torch.from_numpy(audio[None])
    voice = torch.from_numpy(ref[None, :2*RATE])
    return model(x, voice)[0].numpy()


def evaluate(model, folder, full_data=None):
    data = make_set(False, full_data)
    rng = np.random.default_rng(812)
    rows = []
    for group, count in (('F', 32), ('D', 16)):
        for index in range(count):
            name = f'{group}{index:02}'
            ref, parts, people, alternate = mixture(data, rng, group, second_ref=True)
            audio = parts.sum(0)
            with np.load(folder.parent / 'tests' / f'{name}.npz') as fixture:
                if not (np.array_equal(fixture['parts'], parts) and np.array_equal(fixture['ref'], ref[:2*RATE])):
                    raise ValueError(f'Unmatched helper fixture {name}')
                outputs = dict(input=audio, half=0.5*audio, regular=fixture['regular'],
                               one_second=fixture['one_second'], ovc=predict(model, audio, ref))
            row = dict(case=name, condition=group, readers=people,
                       scores={key: metrics(parts, value) for key, value in outputs.items()})
            if group == 'F':
                both = overlap_samples(parts)
                if not both.any():
                    raise ValueError(f'No simultaneous speech in {name}')
                row['overlap_seconds'] = float(both.sum()) / RATE
                row['simultaneous'] = {key: metrics(parts[:, both], value[both])
                                       for key, value in outputs.items()}
                swapped = predict(model, audio, alternate)
                row['swapped'] = metrics(parts[[1, 0, 2]], swapped)
                # Selecting each speaker in turn must make that speaker quieter.
                gaps = [v['target_reduction'] - v['other_loss'] for v in (row['scores']['ovc'], row['swapped'])]
                row['min_selection_gap'] = min(gaps)
                if index == 0:
                    for key, wave in dict(**outputs, swapped=swapped, ideal=parts[1], target=parts[0]).items():
                        write_pcm(folder / f'F00-{key}.wav', wave)
            rows.append(row)
            if (index+1) % 8 == 0:
                print('Evaluated', name, flush=True)
    return rows


def project(model, folder):
    # This is a separate Com-Mute test. The desired mix here retains the crowd.
    results = []
    for i in range(18):
        if i % 6 >= 4:
            continue
        data = load(f'test{i:02}')
        parts = data['parts']
        output = predict(model, parts.sum(0), data['reference'])
        results.append(score(parts, output))
    demo = load('demo')
    original = demo['parts'].sum(0)
    output = predict(model, original, demo['reference'])
    write_pcm(folder / 'ovc.wav', output)
    write_pcm(folder / 'regular.wav', demo['baseline'])
    return {
        'target_reduction': median(-r['target_gain_db'] for r in results),
        'other_loss': median(-g for r in results for g in r['others_gain_db']),
        'passes': sum(r['target_gain_db'] <= -15 and min(r['others_gain_db']) >= -3 for r in results),
        'cases': results,
        'demo': {'ovc': measure(demo['parts'], output), 'regular': measure(demo['parts'], demo['baseline'])}
    }


def add_normal_controls(folder):
    """Compare the helper with its usual three-second reference on the same overlap clips."""
    path = folder / 'report.json'
    report = json.loads(path.read_text())
    for row in report['cases']:
        if row['condition'] != 'F':
            continue
        base = folder.parent / 'tests' / row['case']
        with np.load(str(base) + '.npz') as short, np.load(str(base) + '-3s.npz') as normal:
            parts = normal['parts']
            if not (np.array_equal(parts, short['parts']) and
                    np.array_equal(normal['ref'][:2*RATE], short['ref'])):
                raise ValueError('The reference comparison requires matched audio')
            both = overlap_samples(parts)
            for key in ('regular', 'one_second'):
                name = key + '_3s'
                row['scores'][name] = metrics(parts, normal[key])
                row['simultaneous'][name] = metrics(parts[:, both], normal[key][both])
    report['summary'] = summarize(report['cases'])
    active = [dict(condition='F', scores=r['simultaneous']) for r in report['cases'] if r['condition'] == 'F']
    report['simultaneous'] = summarize(active)['F']
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main(steps, full_data=None):
    folder = workdir(full_data) / f'run-{steps}'
    state = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=True)
    if state['step'] != steps:
        raise ValueError(f"Training still at step {state['step']}")
    model = Cancellation().eval()
    model.load_state_dict(state['model'])
    torch.set_num_threads(2)
    rows = evaluate(model, folder, full_data)
    main_count = sum(p.numel() for p in model.parameters())
    aux_count = sum(p.numel() for p in model.enroll.parameters())
    report = dict(steps=steps, training=state['history'], main_parameters=main_count - aux_count,
                  aux_parameters=aux_count, summary=summarize(rows), cases=rows,
                  correct_swaps=sum(r.get('min_selection_gap', 0) > 3 for r in rows),
                  project=project(model, folder))
    active = [dict(condition='F', scores=r['simultaneous']) for r in rows if r['condition'] == 'F']
    report['seconds_with_both_voices'] = round(sum(r.get('overlap_seconds', 0) for r in rows), 3)
    report['simultaneous'] = summarize(active)['F']
    torch.set_num_threads(1)
    with np.load(folder.parent / 'tests/F00.npz') as case:
        report['cpu_stream'] = benchmark(model, torch.from_numpy(case['parts'].sum(0)),
                                         torch.from_numpy(case['ref']))
    (folder / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2), report['cpu_stream'], report['correct_swaps'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', default=512, type=int)
    parser.add_argument('--full-data')
    parser.add_argument('--add-normal-controls', action='store_true')
    args = parser.parse_args()
    if args.add_normal_controls:
        add_normal_controls(workdir(args.full_data) / f'run-{args.steps}')
    else:
        main(args.steps, args.full_data)
