"""Build paired training scenes from the verified public archive."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from cancel_data import CACHE, SOURCES, Models, cache_example, examples, readers, read_pcm, normalize

PAIRS = 48


def paired(pool, crowd):
    rng = np.random.default_rng(291)
    for i, (ref, parts, ids) in enumerate(examples(pool, crowd, PAIRS, 291, (110, 220))):
        yield ref, parts, ids
        # Same playback, different enrollment. Never enroll on the same utterance.
        if i % 6 == 5:
            # The only voice is now someone we want to retain.
            person = rng.choice(sorted(set(pool) - set(ids)))
            ids = np.array([person, ids[0]])
        else:
            ids = ids.copy()
            ids[[0, 1]] = ids[[1, 0]]
            person = ids[0]
        swapped = parts.copy()
        swapped[[0, 2]] = parts[[2, 0]]
        candidates = [x for x in pool[person] if not np.allclose(
            normalize(x, 0.04), normalize(swapped[2], 0.04))] if np.any(swapped[2]) else pool[person]
        clip = candidates[rng.integers(len(candidates))]
        start = rng.integers(110 * 16000, 217 * 16000)
        bed = crowd[start:start + len(clip)]
        yield normalize(clip, 0.039) + normalize(bed, 0.009), swapped, ids


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    pool = readers(40)
    if set(pool) & {p.stem.split('-')[0] for p in SOURCES.glob('*-*.wav')}:
        raise ValueError('Training and evaluation readers overlap')
    print({k: len(v) for k, v in pool.items()}, flush=True)
    models = Models()

    def prepare(item):
        i, (ref, parts, ids) = item
        name = f'paired{i:02}'
        cache_example(models, name, ref, parts, ids)
        return name

    with ThreadPoolExecutor(max_workers=2) as workers:
        for name in workers.map(prepare, enumerate(paired(pool, read_pcm(SOURCES / 'arena.wav')))):
            print(name, flush=True)


if __name__ == '__main__':
    main()
