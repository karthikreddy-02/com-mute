"""Dynamic 16 kHz mixtures for the small OVC reproduction."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import struct
import tarfile
import zlib

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent / 'output'
OUT = ROOT / 'ovc'
RATE = 16000
LENGTH = 3 * RATE


def decode(data):
    samples, rate = sf.read(BytesIO(data), dtype='float32', always_2d=True)
    if rate != RATE or not np.isfinite(samples).all():
        raise ValueError('Expected finite 16 kHz samples')
    return samples[:, 0].copy()


def speech(path):
    # Archive prefixes may end in the middle of an utterance.
    pool = defaultdict(list)
    with tarfile.open(path, 'r|gz') as archive:
        try:
            for item in archive:
                if item.isfile() and item.name.endswith('.flac'):
                    key = Path(item.name).stem.split('-')[0]
                    audio = decode(archive.extractfile(item).read())
                    if len(audio) >= LENGTH:
                        pool[key].append(audio)
        except (tarfile.ReadError, EOFError):
            pass
    return {k: v for k, v in pool.items() if len(v) >= 2}


def noises(split):
    # The downloaded ranges start on ZIP local headers, and end mid-file.
    blob = (OUT / f'{split}.part').read_bytes()
    offset = 0
    result = []
    while offset + 30 <= len(blob):
        magic, _, flags, method, _, _, crc, size, length, n, e = struct.unpack_from(
            '<4s5H3I2H', blob, offset)
        if magic != b'PK\x03\x04' or flags & 8 or method not in (0, 8):
            raise ValueError('Unexpected WHAM entry')
        name = blob[offset + 30:offset + 30 + n].decode()
        start = offset + 30 + n + e
        offset = start + size
        if offset > len(blob):
            break
        if not name.startswith(f'wham_noise/{split}/') or not name.endswith('.wav'):
            continue
        data = blob[start:offset]
        if method == 8:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) != crc or len(data) != length:
            raise ValueError('Corrupt WHAM sample')
        x = decode(data)
        if len(x) >= LENGTH:
            result.append(x)
    return result


def full_set(root, train):
    # Keep only file names in memory when training on the full public corpora.
    folder = Path(root) / 'LibriSpeech' / ('train-clean-360' if train else 'test-clean')
    pool = defaultdict(list)
    for path in sorted(folder.glob('*/*/*.flac')):
        if sf.info(path).frames >= LENGTH:
            pool[path.parent.parent.name].append(path)
    noise_dir = Path(root) / 'wham_noise' / ('tr' if train else 'tt')
    noise = [p for p in sorted(noise_dir.glob('*.wav')) if sf.info(p).frames >= LENGTH]
    speakers = {name: clips for name, clips in pool.items() if len(clips) >= 2}
    if len(speakers) < 2 or not noise:
        raise ValueError(f'Check LibriSpeech and wham_noise subdirectories of {root}')
    return speakers, noise


def make_set(train, full_data=None):
    if full_data is not None:
        return full_set(full_data, train)
    pool = speech(OUT / 'train.part' if train else ROOT / 'cancel/readers.part')
    noise = noises('tr' if train else 'tt')
    if len(pool) < 2 or not noise:
        raise ValueError('Insufficient speech or noise. Run prepare_ovc.py first.')
    return pool, noise


def rms(x):
    return np.sqrt(np.mean(x*x))


def crop(x, rng):
    if isinstance(x, Path):
        x = decode(x.read_bytes())
    start = rng.integers(len(x) - LENGTH + 1)
    segment = x[start:start + LENGTH]
    return segment * (0.04 / max(rms(segment), 1e-7))


def mixture(dataset, rng, condition='train', second_ref=False):
    pool, noise = dataset
    a, b = rng.choice(sorted(pool), 2, replace=False)
    enroll, turn = rng.choice(len(pool[a]), 2, replace=False)
    ref = crop(pool[a][enroll], rng)
    target = crop(pool[a][turn], rng)
    other_index = rng.integers(len(pool[b]))
    other = crop(pool[b][other_index], rng)
    target *= 10 ** (rng.uniform(-5, 5) / 20)
    background = crop(noise[rng.integers(len(noise))], rng)
    if condition == 'train':
        snr = rng.uniform(0, 25)
        if rng.random() < 0.1:
            target.fill(0)
        if rng.random() < 0.1:
            other.fill(0)
    elif condition == 'F':
        snr = rng.uniform(10, 20)
    elif condition == 'D':
        snr = rng.uniform(0, 10)
        target.fill(0)
    else:
        raise ValueError(condition)
    level = rms(target + other)
    background *= ((level or 0.04) / 0.04) * 10 ** (-snr / 20)
    result = ref, np.stack((target, other, background)), [str(a), str(b)]
    if second_ref:
        # Alternate passage. Keep the main random stream identical to the helper fixtures.
        alternate = pool[b][(other_index + 1) % len(pool[b])]
        return (*result, crop(alternate, np.random.default_rng(other_index)))
    return result


def workdir(full_data):
    return OUT if full_data is None else OUT / 'full'
