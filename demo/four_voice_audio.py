"""Run four independent VoxLock estimates on each public test mix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np
import soxr

from compare import BLOCK, INTRO, RATE, ROOT, Models, make_scene, normalize, read_pcm
from compare_delays import Inline, OneSecondFilter, SOURCES
from compare_pipeline import score
from identity_trace import examples
from ovc_audio import LENGTH, crop, make_set

OUT = ROOT / 'demo/output/four_voices'
REPLAYS = ('F05', 'F23', 'N06', 'N08', 'N20', 'D12')
SERIAL_CHECKS = ('M00', 'V07')


def four_speakers():
    """Rotate the selected voice on fixed mixtures with distinct reference passages."""
    crowd = read_pcm(SOURCES / 'arena.wav')
    for fresh, count, seed in [(False, 16, 6102), (True, 8, 7853)]:
        pool, _ = make_set(fresh)
        rng = np.random.default_rng(seed)
        for i in range(count):
            ids = rng.choice(sorted(pool), 4, replace=False)
            parts, refs = [], []
            for reader in ids:
                clips = pool[reader]
                enroll, spoken = rng.choice(len(clips), 2, replace=False)
                refs.append(crop(clips[enroll], rng))
                parts.append(crop(clips[spoken], rng) * 10 ** (rng.uniform(-5, 5) / 20))
            start = rng.integers(0, len(crowd) - LENGTH + 1)
            parts.append(normalize(crowd[start:start + LENGTH], rng.uniform(0.004, 0.014)))
            yield ('V' if fresh else 'M') + f'{i:02}', np.stack(refs), np.stack(parts), False


def cases():
    # Public listening example. Keep the original speaker numbering.
    parts, ref = make_scene(SOURCES)
    refs = [ref[:LENGTH] if k == 3 else normalize(read_pcm(SOURCES / (INTRO[k] + '.wav'))[:LENGTH], 0.039)
            for k in range(1, 5)]
    yield 'demo', np.stack(refs), parts, False
    yield from four_speakers()
    for name, ref, parts, others, extra in examples():
        if not name.startswith('S') and name not in REPLAYS:
            continue
        # The selected voice is first. Fill unused profiles with unrelated
        # enrolled readers to check what happens when some people are silent.
        refs = np.stack([ref, *others, *extra[:3 - len(others)]])
        if len(parts) == 3:
            parts = np.stack([*parts[:2], np.zeros_like(ref), np.zeros_like(ref), parts[2]])
        yield name, refs, parts, name in ('N06', 'N08')


def estimate(models, workers, source, refs, wide):
    filters = [OneSecondFilter(models, ref, wide=wide) for ref in refs]
    lag = filters[0].lag_48k
    length = 3 * BLOCK
    pad = (filters[0].delay_blocks + 2) * length
    frames, times = [], []
    for block in np.pad(source, (0, pad)).reshape(-1, length):
        start = perf_counter()
        if workers is None:
            frames.append([f.estimate(block) for f in filters])
        else:
            jobs = [workers.submit(f.estimate, block) for f in filters]
            frames.append([job.result() for job in jobs])
        times.append((perf_counter() - start) * 1000)
    tracks = np.concatenate(frames, axis=1)[:, lag:lag + len(source):3]
    return tracks, np.array(times[:len(source) // length])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Reuse clips from this run after an interruption')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    models = Models()
    models.checker.shutdown()
    models.checker = Inline()
    prior = json.loads((ROOT / 'docs/results/pipeline.json').read_text())
    expected = {r['case']: r for r in prior['cases']}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for name, refs, parts, wide in cases():
            path = OUT / f'{name}.npz'
            if path.exists() and args.resume:
                continue
            source = soxr.resample(parts.sum(axis=0), RATE, 48000, quality='HQ')
            tracks, times = estimate(models, workers, source, refs, wide)
            mixture = source[::3]
            if name in expected:
                layout = parts if name.startswith('S') else parts[[0, 1, 4]]
                actual = score(layout, mixture - 0.94 * tracks[0])
                if actual != expected[name]['wide' if wide else 'legacy']:
                    raise ValueError(f'{name}: different baseline {actual}')
            tmp = OUT / f'{name}.partial.npz'
            np.savez(tmp, parts=parts, tracks=tracks, mixture=mixture, wide=wide, times=times)
            tmp.replace(path)
            print(name, np.percentile(times, [50, 95]).round(2), flush=True)

    for name, refs, parts, wide in four_speakers():
        if name not in SERIAL_CHECKS:
            continue
        source = soxr.resample(parts.sum(axis=0), RATE, 48000, quality='HQ')
        tracks, times = estimate(models, None, source, refs, wide)
        with np.load(OUT / f'{name}.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(tracks, data['tracks'])
        np.save(OUT / f'{name}-serial.npy', times)
        print(name, 'identical serial estimates', flush=True)


if __name__ == '__main__':
    main()
