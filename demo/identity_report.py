"""Compare speaker checks with identical VoxLock estimates. No live browser changes."""
import json
from itertools import chain
import numpy as np
import soxr

from compare import BLOCK, RATE, ROOT
from compare_pipeline import score
from host import AudioConverter, OneSecondFilter, OVERLAP, VoiceFilter
from identity_trace import MODES, OUT, examples, speech_examples


def rival_check(target, rival, confidence):
    """Reduce subtraction only if a different enrolled speaker clearly wins."""
    reject = (rival >= 0.35) & (rival - target >= 0.10)
    return np.where(reject, 0.2, confidence)


def stricter_check(target):
    """Keep the old lower limit but require 0.35 for full subtraction."""
    return np.clip((target - 0.03) / (0.35 - 0.03), 0.2, 1.0)


class Replay:
    """Apply the same level check and ramp after the 21-block wait.

    Inline verification in the trace means each 80 ms decision is ready for
    both 40 ms blocks. Align by removing the queue delay at both ends.
    """

    def __init__(self, reference, source, parts, raw, wide):
        self.reference_power = max(float(np.mean(reference ** 2)), 1e-9)
        self.source = source
        self.parts = parts
        self.wide = wide
        self.start = AudioConverter(wide).lag + 3 * OVERLAP
        size = 3 * BLOCK
        count = (len(source) + self.start + size - 1) // size
        self.raw = raw[:count]
        self.step = OneSecondFilter.check_step
        self.decisions = (count + self.step - 1) // self.step

    def estimate(self, gains=None):
        converter = AudioConverter(self.wide)
        self.gain = 1.0
        frames = []
        for i, voice in enumerate(self.raw.copy()):
            if gains is not None:
                self.confidence = float(gains[i // self.step])
                VoiceFilter.apply_gain(self, voice)
            frames.append(converter.to_browser(voice))
        return np.concatenate(frames)[self.start:self.start + len(self.source):3]

    def render(self, gains=None):
        return score(self.parts, self.source[::3] - 0.94 * self.estimate(gains))


def analyze(path, ref, parts, source, mode, expected):
    with np.load(path, allow_pickle=False) as data:
        replay = Replay(ref, source, parts, data['raw'], mode == 'wide')
        target, known, extra, original = data['checks'][:replay.decisions].T
        clean, whole = data['clean'], data['whole']
        if expected is None:
            expected = json.loads(str(data['baseline']))
    rivals = np.maximum(known, extra)
    candidate = rival_check(target, rivals, original)
    baseline = replay.render(original)
    if baseline != expected:
        raise ValueError(f'Cannot reproduce {path.stem}: {baseline} vs {expected}')
    modified = candidate < original
    # Test unrelated voices alone to simulate a missing speaker profile.
    unrelated = rival_check(target, extra, original)
    return dict(
        clean_similarity=clean.astype(float).round(3).tolist(),
        estimate_similarity=whole.astype(float).round(3).tolist(),
        checks=len(target), full=int(sum(original >= 0.999)),
        full_despite_other=int(sum((known >= target + 0.10) & (original >= 0.999))),
        changed=int(sum(modified)),
        raw=replay.render(),
        level_only=replay.render(np.ones_like(original)),
        current=baseline,
        stricter=replay.render(stricter_check(target)),
        known=replay.render(candidate) if modified.any() else baseline,
        missing=replay.render(unrelated) if (unrelated < original).any() else baseline)


def summarize(rows, key):
    items = [r[key] for r in rows]
    return dict(cases=len(items), passes=sum(s['passed'] for s in items),
                other_over_3=sum(max(s['other_db']) > 3 for s in items),
                other_reduced_more=sum(s['target_db'] is not None and max(s['other_db']) > s['target_db']
                                       for s in items),
                median_error_db=round(float(np.median([s['error_db'] for s in items])), 2))


def report(rows):
    summary = {}
    for mode in MODES:
        summary[mode] = {}
        for group in sorted({r['case'][0] for r in rows}):
            subset = [r[mode] for r in rows if r['case'][0] == group and mode in r]
            if subset:
                summary[mode][group] = {k: summarize(subset, k)
                                        for k in ('raw', 'level_only', 'current', 'stricter', 'known', 'missing')}
    return dict(summary=summary, cases=rows)


def main():
    prior = json.loads((ROOT / 'docs/results/pipeline.json').read_text())
    expected = {r['case']: r for r in prior['cases']}
    rows = []
    for name, ref, parts, _, _ in chain(examples(), speech_examples(fresh=True)):
        source = soxr.resample(parts.sum(0), RATE, 48000, quality='HQ')
        row = {'case': name}
        for mode in MODES:
            path = OUT / f'{name}-{mode}.npz'
            row[mode] = analyze(path, ref, parts, source, mode, expected.get(name, {}).get(mode))
        rows.append(row)
    data = report(rows)
    (OUT / 'report.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print(json.dumps(data['summary'], indent=2))


if __name__ == '__main__':
    main()
