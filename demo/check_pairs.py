"""Additional overlap and target-absent checks with separate utterances."""
import json
from pathlib import Path
import sys
import numpy as np
from compare import RATE, Models, read_pcm, render, normalize, db

PAIRS = [
    ('84-121123-0008', '84-121123-0012'),
    ('7976-110124-0004', '7976-110124-0015'),
    ('1988-147956-0007', '1988-147956-0023'),
    ('777-126732-0057', '777-126732-0070'),
]


def main():
    folder = Path(sys.argv[1])
    crowd = read_pcm(folder / 'arena.wav')
    models = Models()
    results = []
    for index, (reference, target) in enumerate(PAIRS):
        def speech(name):
            clip = read_pcm(folder / (name + '.wav'))[:3 * RATE]
            return normalize(np.pad(clip, (0, 3 * RATE - len(clip))), 0.039)

        ref = speech(reference)
        ref += normalize(crowd[35 * RATE:38 * RATE], 0.009)
        other = PAIRS[(index + 1) % len(PAIRS)][1]
        # First three seconds contain both speakers. The other voice then
        # continues alone over the crowd, using a different utterance.
        unwanted = np.pad(speech(target), (0, 3 * RATE))
        keep = np.concatenate([speech(other), speech(PAIRS[(index + 1) % len(PAIRS)][0])])
        start = (45 + index * 15) * RATE
        bed = normalize(crowd[start:start + len(keep)], 0.009)
        original = unwanted + keep + bed
        output, _ = render(models, ref, original)
        overlap = slice(0, 3 * RATE)
        solo = slice(3 * RATE, None)
        parts = np.stack([unwanted, keep, bed])
        gains = np.linalg.lstsq(parts[:, overlap].T, output[overlap], rcond=None)[0]
        solo_gains = np.linalg.lstsq(parts[1:, solo].T, output[solo], rcond=None)[0]
        ideal = keep + bed
        results.append({
            'target': target, 'other': other,
            'overlap_gain_db_target_other_crowd': [round(db(k), 2) for k in gains],
            'other_alone_gain_db': round(db(solo_gains[0]), 2),
            'error_improvement_db': round(db(np.linalg.norm(unwanted) / np.linalg.norm(output - ideal)), 2)
        })
        print(results[-1], flush=True)
    (Path(__file__).parent / 'output/pairs.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
