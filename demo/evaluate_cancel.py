"""Train and test two direct output masks against the existing Mac helper offline."""
import json
import time

import numpy as np
from cancel_data import CACHE
from cancel_mask import Mask, STEP, identity_scores
from compare import BLOCK, Models, db, measure, write_pcm

VARIANTS = {'past': 0, 'preview': 2 * STEP}
METHODS = ('current', 'unguarded', 'subtract_past', 'subtract_preview', *VARIANTS)
ROLES = ('two', 'three', 'four', 'late_entry', 'absent', 'alone')


def load(name):
    with np.load(CACHE / (name + '.npz'), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def score(parts, output):
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite output')
    wanted = parts[[0, 1, 3, 4]].sum(axis=0)
    error = np.linalg.norm(output - wanted)
    present = [i for i in range(5) if np.any(parts[i])]
    coefficients = np.linalg.lstsq(parts[present].T, output, rcond=None)[0]
    gains = {str(i + 1): round(db(g), 2) for i, g in zip(present, coefficients)}
    return {
        'relative_error_db': round(db(error / np.linalg.norm(wanted)), 2),
        'target_gain_db': gains.get('3'),
        'others_gain_db': [gains[str(i)] for i in (1, 2, 4) if str(i) in gains],
        'crowd_gain_db': gains.get('5'),
    }


def fit(models):
    masks = {name: Mask() for name in VARIANTS}
    readers = set()
    for i in range(48):
        data = load(f'train{i:02}')
        readers.update(data['ids'])
        parts = data['parts']
        mix = parts.sum(axis=0)
        wanted = parts[[0, 1, 3, 4]].sum(axis=0)
        for name, future in VARIANTS.items():
            scores = identity_scores(models, data['reference'], data['raw'], future)
            masks[name].fit_one(mix, data['raw'], scores, wanted)
    for name, model in masks.items():
        model.finish()
        np.save(CACHE / (name + '-gains.npy'), model.gains)
    return readers, masks


def subtract_with_scores(mix, raw, reference, scores):
    """Offline control. Give subtraction the same identity checks as the mask."""
    reference_power = np.mean(reference ** 2)
    output = mix.copy()
    previous = 1.0
    for start in range(0, len(raw), BLOCK):
        voice = raw[start:start+BLOCK]
        confidence = np.clip((scores[start // STEP] - 0.03) / 0.12, 0.2, 1.0)
        relative = np.sqrt(np.mean(voice ** 2) / reference_power)
        gain = confidence * np.clip((relative - 0.07) / 0.24, 0.14, 1.0)
        envelope = np.full_like(voice, gain)
        ramp = min(len(voice), 128)
        envelope[:ramp] = np.linspace(previous, gain, ramp)
        output[start:start+BLOCK] -= 0.94 * voice * envelope
        previous = gain
    return output


def evaluate(models, masks, data):
    mix = data['parts'].sum(axis=0)
    results = {'current': data['baseline'], 'unguarded': mix - 0.94 * data['raw']}
    for name, future in VARIANTS.items():
        scores = identity_scores(models, data['reference'], data['raw'], future)
        results['subtract_' + name] = subtract_with_scores(mix, data['raw'], data['reference'], scores)
        results[name] = masks[name].predict(mix, data['raw'], scores)
    return results


def summary(rows):
    def median(values):
        return round(float(np.median(values)), 2)
    out = {}
    for name in METHODS:
        selected = [row[name] for row in rows if row['case'] != 'absent']
        absent = [row[name] for row in rows if row['case'] == 'absent']
        out[name] = {
            'median_target_gain_db': median([r['target_gain_db'] for r in selected]),
            'median_other_voice_gain_db': median([g for r in selected for g in r['others_gain_db']]),
            'median_crowd_gain_db': median([r['crowd_gain_db'] for r in selected]),
            'median_absent_error_db': median([r['relative_error_db'] for r in absent]),
            'median_error_change_from_current_db': median([
                row[name]['relative_error_db'] - row['current']['relative_error_db'] for row in rows
            ]),
            'lower_error_count': sum(row[name]['relative_error_db'] < row['current']['relative_error_db']
                                     for row in rows)
        }
    return out


def comparisons(rows):
    pairs = [('preview', 'current'), ('preview', 'past'), ('preview', 'subtract_preview'),
             ('subtract_preview', 'subtract_past'), ('past', 'subtract_past')]
    result = {}
    for a, b in pairs:
        diffs = np.array([row[a]['relative_error_db'] - row[b]['relative_error_db'] for row in rows])
        result[a + '_vs_' + b] = {
            'lower_error_count': int(np.sum(diffs < 0)),
            'median_error_change_db': round(float(np.median(diffs)), 3),
        }
    return result


def overlap_summary(rows):
    """Report only mixtures where both the target and another speaker have audio."""
    overlap = [row for row in rows if row['case'] not in ('alone', 'absent')]
    out = {'count': len(overlap)}
    for method in METHODS:
        def median(values):
            return round(float(np.median(values)), 3)

        out[method] = {
            'target_gain_db': median([r[method]['target_gain_db'] for r in overlap]),
            'other_gain_db': median([g for r in overlap for g in r[method]['others_gain_db']]),
            'crowd_gain_db': median([r[method]['crowd_gain_db'] for r in overlap]),
            'more_target_reduction_than_current': sum(
                r[method]['target_gain_db'] < r['current']['target_gain_db'] for r in overlap),
            'more_target_reduction_than_trained_preview': sum(
                r[method]['target_gain_db'] < r['preview']['target_gain_db'] for r in overlap),
        }
    return out


def main():
    models = Models()
    start = time.perf_counter()
    train_ids, masks = fit(models)
    print('Fit in', round(time.perf_counter() - start, 1), 'seconds', flush=True)
    tests = []
    for index in range(18):
        data = load(f'test{index:02}')
        if set(data['ids']) & train_ids:
            raise ValueError('Speaker overlap with training')
        row = {'case': ROLES[index % 6], 'ids': data['ids'].tolist()}
        for name, output in evaluate(models, masks, data).items():
            row[name] = score(data['parts'], output)
        tests.append(row)
    demo = load('demo')
    if set(demo['ids']) & train_ids:
        raise ValueError('Speaker overlap with demo')
    scores = {}
    for name, output in evaluate(models, masks, demo).items():
        write_pcm(CACHE / (name + '.wav'), output)
        scores[name] = measure(demo['parts'], output)
    report = {'train_ids': sorted(train_ids), 'demo': scores, 'summary': summary(tests),
              'paired': comparisons(tests), 'overlap': overlap_summary(tests), 'cases': tests}
    (CACHE / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Demo', scores)
    print('Paired', report['paired'])
    for name, stats in report['summary'].items():
        print(name, stats)


if __name__ == '__main__':
    main()
