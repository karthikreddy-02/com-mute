"""Make repeatable public mixtures and cache the frozen separator's predictions."""
from collections import defaultdict
from pathlib import Path
import tarfile

import numpy as np

from compare import (ROOT, RATE, Models, VoiceFilter, make_scene, normalize,
                     read_pcm, render_filter, upsample)
from prepare import convert, fetch

CACHE = ROOT / 'demo/output/cancel'
SOURCES = ROOT / 'demo/output/sources'
URL = 'https://www.openslr.org/resources/12/test-clean.tar.gz'
SHA256 = '28415842ce36cdcc67ab7b5c0c78cba6ab41d8d2b17f3637f1264c0214223672'
LIMIT = 64 * 1024 * 1024
LENGTH = RATE * 3


def readers(limit=10):
    # A custom training split for this experiment. No LibriSpeech benchmark claims.
    source = CACHE / 'readers.part'
    fetch(source, URL, SHA256, '--range', f'0-{LIMIT - 1}', '--max-filesize', str(LIMIT))
    audio = defaultdict(list)
    with tarfile.open(source, 'r|gz') as archive:
        try:
            for item in archive:
                name = Path(item.name)
                if not item.isfile() or name.suffix != '.flac':
                    continue
                person = name.stem.split('-')[0]
                if len(audio[person]) == limit:
                    continue
                data = archive.extractfile(item).read()
                convert(data, CACHE / 'reader.wav')
                x = read_pcm(CACHE / 'reader.wav')
                if len(x) >= LENGTH:
                    audio[person].append(x[:LENGTH])
        except (tarfile.ReadError, EOFError):
            # Only the verified prefix is downloaded. Discard any partial final entry.
            pass
    (CACHE / 'reader.wav').unlink(missing_ok=True)
    return {k: v for k, v in audio.items() if len(v) >= 10}


class FrozenFilter(VoiceFilter):
    """Tap raw 16 kHz estimates before the existing protection and mix controls."""

    def __init__(self, models, ref):
        super().__init__(models, ref)
        self.blocks_raw = []

    def protect_other_sounds(self, voice):
        self.blocks_raw.append(voice.copy())
        super().protect_other_sounds(voice)


def cache_example(models, name, ref, parts, ids):
    original = parts.sum(axis=0)
    processor = FrozenFilter(models, ref)
    baseline, _ = render_filter(processor, original)
    # compare.upsample uses a centered filter. Undo only the remaining group delay.
    lag = processor.lag_48k - processor.converter.lag // 2
    raw = upsample(np.concatenate(processor.blocks_raw), processor.converter.kernel)
    raw = raw[lag:lag + len(original) * 3:3]
    np.savez(CACHE / (name + '.npz'), parts=parts, baseline=baseline, raw=raw, ids=ids,
             reference=ref)


def examples(pool, crowd, count, seed, region):
    rng = np.random.default_rng(seed)

    def bed():
        start = rng.integers(region[0] * RATE, region[1] * RATE - LENGTH)
        return normalize(crowd[start:start + LENGTH], rng.uniform(0.004, 0.014))

    for n in range(count):
        # Cycle through two, three and four speakers, late entry, absence and solo speech.
        role = n % 6
        ids = rng.choice(sorted(pool), size=4, replace=False)
        enrollment, turn = rng.choice(len(pool[ids[0]]), size=2, replace=False)
        ref = normalize(pool[ids[0]][enrollment], 0.039) + bed()
        parts = np.zeros((5, LENGTH), dtype='f')
        if role != 4:
            parts[2] = normalize(pool[ids[0]][turn], rng.uniform(0.028, 0.052))
            if role == 3:
                parts[2, :RATE] = 0
        others = (1, 2, 3, 1, 2, 0)[role]
        for k, row in enumerate((0, 1, 3)[:others]):
            choices = pool[ids[k + 1]]
            clip = choices[rng.integers(len(choices))]
            parts[row] = normalize(clip, rng.uniform(0.021, 0.048))
        parts[4] = bed()
        yield ref, parts, ids[:1 + others]


def cases():
    CACHE.mkdir(parents=True, exist_ok=True)
    pool = readers()
    demo_ids = {p.stem.split('-')[0] for p in SOURCES.glob('*-*.wav')}
    if set(pool) & demo_ids or len(pool) < 6:
        raise ValueError('Need at least six readers disjoint from the demo')
    print('Training speakers:', sorted(pool), flush=True)
    crowd = read_pcm(SOURCES / 'arena.wav')
    # Test audio uses different people and a different segment of stadium audio.
    for n, (ref, parts, ids) in enumerate(examples(pool, crowd, 48, 17, (110, 220))):
        yield f'train{n:02}', ref, parts, ids
    stems, reference = make_scene(SOURCES)
    yield 'demo', reference[:LENGTH], stems, ['2277','2086','2035','777']
    test = defaultdict(list)
    for p in sorted(SOURCES.glob('*-*.wav')):
        clip = read_pcm(p)[:LENGTH]
        test[p.stem.split('-')[0]].append(np.pad(clip, (0, LENGTH - len(clip))))
    for n, (ref, parts, ids) in enumerate(examples(test, crowd, 18, 53, (40, 105))):
        yield f'test{n:02}', ref, parts, ids


def main():
    models = Models()
    for name, ref, parts, ids in cases():
        cache_example(models, name, ref, parts, ids)
        print('Prepared', name, flush=True)


if __name__ == '__main__':
    main()
