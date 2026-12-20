"""Record the existing one-second helper's decisions on the public comparison clips."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import soxr

from compare import BLOCK, RATE, ROOT, Models, normalize, read_pcm
from compare_delays import Inline, OneSecondFilter, SOURCES, scenes
from compare_pipeline import render, score
from host import OVERLAP
from ovc_audio import crop, make_set, mixture

OUT = ROOT / 'demo/output/identity'
MODES = ('legacy', 'wide')


def speech_examples(fresh=False):
    """Keep the previous RNG sequence. Draw separate validation mixes from six other readers."""
    data = make_set(fresh)
    rng = np.random.default_rng(4391 if fresh else 812)
    groups = [('V', 24), ('A', 8)] if fresh else [('F', 32), ('D', 16), ('N', 32)]
    for group, count in groups:
        for i in range(count):
            condition = 'D' if group in ('A', 'D') else 'F'
            ref, parts, ids, other = mixture(data, rng, condition, second_ref=True)
            unused = [k for k in sorted(data[0]) if k not in ids]
            extra = [crop(data[0][k][0], np.random.default_rng(i)) for k in unused]
            yield f'{group}{i:02}', ref, parts, [other], extra


def examples():
    """Use independent passages for the other voices, never the speech in the mix."""
    yield from speech_examples()
    # Each stadium track uses the first three seconds of one file at a
    # different level. Exclude that recording before picking another sample.
    pool = {}
    for path in sorted(SOURCES.glob('*-*.wav')):
        x = read_pcm(path)[:3 * RATE]
        pool.setdefault(path.stem.split('-')[0], []).append(np.pad(x, (0, 3 * RATE - len(x))))
    for i, (kind, ref, parts, ids) in enumerate(scenes()):
        if kind != 'overlap':
            continue
        parts = parts[[2, 0, 1, 3, 4]]
        others = []
        for reader, track in zip(ids[1:], parts[1:-1]):
            matches = [normalize(x, 1) for x in pool[reader]]
            same = [np.allclose(x, normalize(track, 1), atol=1e-5) for x in matches]
            if sum(same) != 1:
                raise ValueError(f'Cannot identify the source recording for {reader}')
            others.append(normalize(matches[same.index(False)], 0.039))
        extra = [normalize(pool[k][0], 0.039) for k in sorted(pool) if k not in ids]
        yield f'S{i:02}', ref, parts, others, extra


class Recorder:
    """Observe the verifier vectors without changing the helper's gain or timing."""

    def __init__(self, models):
        self.encoder = models.encoder
        self.separator = models.separator
        self.checker = Inline()
        self.models = models

    def identity(self, audio):
        self.vector = self.models.identity(audio)
        return self.vector


class Trace(OneSecondFilter):
    def __init__(self, models, ref, wide, known, extra):
        super().__init__(Recorder(models), ref, wide=wide)
        self.known = known
        self.extra = extra
        self.raw = []
        self.checks = []

    def protect_other_sounds(self, voice):
        self.raw.append(voice.copy())
        super().protect_other_sounds(voice)

    def check_identity(self, segment):
        self.models.vector = None
        confidence = super().check_identity(segment)
        vector = self.models.vector
        if vector is None:
            scores = (-1, -1, -1)
        else:
            scores = (self.target @ vector, max(self.known @ vector), max(self.extra @ vector))
        self.checks.append((*scores, confidence))
        return confidence


def trace(models, example, mode, expected):
    name, ref, parts, others, extra = example
    known = np.stack([models.identity(a) for a in others])
    distractors = np.stack([models.identity(a) for a in extra])
    processor = Trace(models, ref, mode == 'wide', known, distractors)
    source = soxr.resample(parts.sum(0), RATE, 48000, quality='HQ')
    estimate = render(processor, source, mode)
    result = score(parts, (source - 0.94 * estimate)[::3])
    if expected is not None and result != expected:
        raise ValueError(f'{name} {mode}: unexpected baseline {result} vs {expected}')
    raw = np.stack(processor.raw)
    start = OVERLAP + processor.converter.lag // 6
    whole = raw.ravel()[start:start + len(ref)]
    # Diagnostic only. No clean tracks or whole-clip scores enter the candidate decision.
    voices = [a for a in parts[:-1] if np.any(a)]
    clean = [models.identity(a) @ processor.target for a in voices]
    extracted = models.identity(whole)
    partial = OUT / f'{name}-{mode}.partial.npz'
    np.savez(partial, raw=raw, baseline=json.dumps(result),
             checks=processor.checks, clean=clean,
             whole=[processor.target @ extracted, max(known @ extracted)])
    partial.replace(OUT / f'{name}-{mode}.npz')
    return name, mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-readers', action='store_true', help='Run only the additional 32 clips')
    parser.add_argument('--resume', action='store_true', help='Skip complete traces from this same run')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    baseline = json.loads((ROOT / 'docs/results/pipeline.json').read_text())
    expected = {r['case']: r for r in baseline['cases']}
    models = Models()
    models.checker.shutdown()
    items = speech_examples(fresh=True) if args.new_readers else examples()
    jobs = [(item, mode) for item in items for mode in MODES]
    if args.resume:
        jobs = [(ex, mode) for ex, mode in jobs if not (OUT / f'{ex[0]}-{mode}.npz').exists()]

    def run(job):
        example, mode = job
        return trace(models, example, mode, expected.get(example[0], {}).get(mode))

    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, mode in pool.map(run, jobs):
            print(name, mode, flush=True)


if __name__ == '__main__':
    main()
