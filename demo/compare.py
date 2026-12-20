"""Make a reproducible comparison from CC BY 4.0 speech and stadium recordings."""
import argparse
import json
from pathlib import Path
import sys
import time
import wave
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'native'))
from host import Models, VoiceFilter, BLOCK, lowpass

RATE = 16000
TARGET = '2277-149896-0005'
INTRO = {1: '2086-149214-0003', 2: '2035-147960-0000', 4: '777-126732-0019'}
SOURCES = [
    ('2086-149214-0001', 0.0, 4.0, 0),
    ('2035-147960-0008', 4.0, 4.0, 1),
    ('2277-149896-0006', 1.7, 4.5, 2),
    ('2277-149896-0026', 7.3, 4.5, 2),
    ('777-126732-0057', 8.0, 4.0, 3),
]


def read_pcm(path):
    with wave.open(str(path), 'rb') as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
            raise ValueError('Expected mono 16 kHz signed 16-bit WAV')
        return np.frombuffer(f.readframes(f.getnframes()), '<i2').astype('f') / 32768


def write_pcm(path, samples, rate=RATE):
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, rate, 0, 'NONE', ''))
        f.writeframes((np.clip(samples, -1, 1) * 32767).round().astype('<i2').tobytes())


def normalize(x, level):
    return x * (level / np.sqrt(np.mean(x * x)))


def make_scene(directory):
    stems = np.zeros((5, 13 * RATE), 'f')
    arena = read_pcm(directory / 'arena.wav')
    stems[4] = normalize(arena[10 * RATE:23 * RATE], 0.009)
    for name, start, duration, voice in SOURCES:
        clip = read_pcm(directory / (name + '.wav'))[:round(duration * RATE)]
        ramp = np.linspace(0, 1, 320)
        clip[:320] *= ramp
        clip[-320:] *= ramp[::-1]
        idx = round(start * RATE)
        stems[voice, idx:idx + len(clip)] = normalize(clip, 0.039)
    # Other words from the same reader, with a different interval of crowd audio.
    reference = normalize(read_pcm(directory / (TARGET + '.wav'))[:4 * RATE], 0.039)
    reference += normalize(arena[27 * RATE:31 * RATE], 0.009)
    return stems, reference


def upsample(mono, kernel=None):
    raw = np.zeros(len(mono) * 3, 'f')
    raw[::3] = mono * 3
    return np.convolve(raw, lowpass() if kernel is None else kernel, mode='same')


def render(models, reference, mixture):
    return render_filter(VoiceFilter(models, reference), mixture)


def render_filter(processor, mixture):
    x = upsample(mixture)
    predictions = []
    times = []
    size = BLOCK * 3
    lag = processor.lag_48k
    padded = np.pad(x, (0, lag + size))
    for i in range(0, len(x) + lag, size):
        before = time.perf_counter()
        predictions.append(processor.estimate(padded[i:i + size]))
        times.append(1000 * (time.perf_counter() - before))
    estimate = np.concatenate(predictions)[lag:lag + len(x)]
    return (x - 0.94 * estimate)[::3], times


def db(ratio):
    return float(20 * np.log10(np.maximum(abs(ratio), 1e-8)))


def measure(stems, result):
    # Relative projection onto the known source tracks is not intelligibility.
    # Include error against the ideal mix to count distortion and residual speech.
    coefs = np.linalg.lstsq(stems.T, result, rcond=None)[0]
    ideal = stems[[0, 1, 3, 4]].sum(axis=0)
    return {
        'gain_db_voices_1_2_3_4_crowd': [round(db(k), 2) for k in coefs],
        'error_improvement_db': round(db(np.linalg.norm(stems[2]) / np.linalg.norm(result - ideal)), 2)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'demo/output')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    stems, ref = make_scene(args.sources)
    for number, name in INTRO.items():
        clip = read_pcm(args.sources / (name + '.wav'))[:4 * RATE]
        write_pcm(args.out / f'intro-{number}.wav', normalize(clip, 0.039))
    mix = stems.sum(axis=0)
    models = Models()
    result, times = render(models, ref[:3 * RATE], mix)
    ideal = mix - stems[2]
    for name, data in [('original', mix), ('filtered', result), ('ideal', ideal), ('reference', ref)]:
        write_pcm(args.out / (name + '.wav'), data)
    np.save(args.out / 'stems.npy', stems)
    stats = measure(stems, result)
    stats['compute_ms_per_40ms_p50_p95_max'] = np.percentile(times, [50, 95, 100]).round(2).tolist()
    stats['blocks'] = len(times)
    stats['over_40ms'] = sum(ms > 40 for ms in times)
    print(json.dumps(stats, indent=2))
    (args.out / 'scores.json').write_text(json.dumps(stats, indent=2) + '\n')


if __name__ == '__main__':
    main()
