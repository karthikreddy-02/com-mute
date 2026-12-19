"""Check selection on the same 12 overlap recordings with another target."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from cancel_data import LENGTH, SOURCES, Models, cache_example, normalize, read_pcm
from evaluate_cancel import load


def swap(data):
    parts = data['parts'][[2, 1, 0, 3, 4]]
    ids = data['ids'].copy()
    ids[[0, 1]] = ids[[1, 0]]
    for path in sorted(SOURCES.glob(f'{ids[0]}-*.wav')):
        clip = read_pcm(path)[:LENGTH]
        clip = np.pad(clip, (0, LENGTH - len(clip)))
        if not np.allclose(normalize(clip, 0.04), normalize(parts[2], 0.04)):
            # Separate crowd segment outside training and test mixtures.
            crowd = read_pcm(SOURCES / 'arena.wav')[30 * 16000:30 * 16000 + LENGTH]
            return normalize(clip, 0.039) + normalize(crowd, 0.009), parts, ids
    raise ValueError(f'No independent enrollment for {ids[0]}')


def main():
    models = Models()
    def prepare(i):
        cache_example(models, f'swap{i:02}', *swap(load(f'test{i:02}')))
    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(prepare, [i for i in range(18) if i % 6 < 4]))


if __name__ == '__main__':
    main()
