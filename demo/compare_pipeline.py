"""Compare rate conversion and suppression on the same 48 kHz input, offline."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import soxr

from compare import BLOCK, RATE, ROOT, Models, db
from compare_delays import Inline, OneSecondFilter, scenes
from host import OVERLAP
from ovc_audio import make_set, mixture


def cases():
    data = make_set(False)
    rng = np.random.default_rng(812)
    for group, count in [('F', 32), ('D', 16), ('N', 32)]:
        for i in range(count):
            ref, parts, _ = mixture(data, rng, 'D' if group == 'D' else 'F')
            yield f'{group}{i:02}', ref, parts
    for i, (kind, ref, parts, _) in enumerate(scenes()):
        if kind == 'overlap':
            # Use the same layout for every case: selected, other voices, noise.
            yield f'S{i:02}', ref, parts[[2, 0, 1, 3, 4]]


def render(processor, source, method):
    # Flush with silence through the actual helper, including its scene resets.
    flush = processor.delay_blocks + 2
    if method == 'soxr':
        # Control for VoxLock's real-time resampling quality. This test aligns
        # whole clips. It cannot measure variable streaming buffer deadlines.
        audio = soxr.resample(source, 48000, RATE, quality='LQ')
        blocks = np.pad(audio, (0, flush * BLOCK)).reshape(-1, BLOCK)
        voice = np.concatenate([processor.separate(b) for b in blocks])
        start = processor.delay_blocks * BLOCK + OVERLAP
        return soxr.resample(voice[start:start + len(audio)], RATE, 48000, quality='LQ')
    if method not in ('legacy', 'wide'):
        raise ValueError(method)
    blocks = np.pad(source, (0, flush * BLOCK * 3)).reshape(-1, 3 * BLOCK)
    voice = np.concatenate([processor.estimate(b) for b in blocks])
    start = processor.lag_48k
    return voice[start:start + len(source)]


def score(parts, output):
    # Score concurrent speech only for two-reader mixes. Stadium and absent
    # controls use the entire clip, like the previous helper benchmarks.
    if len(parts) == 3 and np.any(parts[0]):
        power = np.mean(parts[:2].reshape(2, -1, RATE // 50)**2, axis=-1)
        both = np.repeat((power > 0.01 * power.mean(axis=1, keepdims=True)).all(axis=0), RATE // 50)
        parts, output = parts[:, both], output[both]
    present = np.any(parts != 0, axis=1)
    gains = np.linalg.lstsq(parts[present].T, output, rcond=None)[0]
    target = -db(gains[0]) if present[0] else None
    others = [-db(g) for g in gains[int(present[0]):-1]]
    ideal = parts[1:].sum(0)
    error = db(np.linalg.norm(output - ideal) / np.linalg.norm(ideal))
    return dict(target_db=None if target is None else round(target, 3),
                other_db=[round(v, 3) for v in others], error_db=round(error, 3),
                passed=bool((target is None or target >= 15) and max(others) <= 3))


def summarize(rows, methods):
    def median(values):
        return round(float(np.median(values)), 2)

    result = {}
    for group in ('F', 'N', 'D', 'S'):
        subset = [r for r in rows if r['case'].startswith(group)]
        if not subset:
            continue
        result[group] = {}
        for method in methods:
            scores = [r[method] for r in subset]
            result[group][method] = dict(
                cases=len(scores), passes=sum(s['passed'] for s in scores),
                target_db=None if group == 'D' else median([s['target_db'] for s in scores]),
                other_db=median([v for s in scores for v in s['other_db']]),
                over_3db=sum(max(s['other_db']) > 3 for s in scores),
                error_db=median([s['error_db'] for s in scores]))
    return result


def main():
    models = Models()
    models.checker.shutdown()
    models.checker = Inline()
    methods = ('legacy', 'wide', 'soxr')

    def run(item):
        name, ref, parts = item
        source = soxr.resample(parts.sum(0), RATE, 48000, quality='HQ')
        row = {'case': name}
        for method in methods:
            helper = OneSecondFilter(models, ref, wide=method == 'wide')
            voice = render(helper, source, method)
            row[method] = score(parts, (source - 0.94 * voice)[::3])
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(run, cases()):
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    report = dict(summary=summarize(rows, methods), cases=rows)
    print(json.dumps(report['summary'], indent=2))
    (ROOT / 'demo/output/pipeline.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
