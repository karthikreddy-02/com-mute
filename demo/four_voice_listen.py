"""Build a self-contained local comparison from the saved four-speaker estimates."""
from base64 import b64encode
import json

import numpy as np

from compare import ROOT, write_pcm
from four_voice import OUT, diagnose, evaluate, load, outputs, overlap

EXAMPLES = {
    'demo': (3, 'Staggered speech'),
    'V07': (2, 'Protection helped'),
    'M00': (4, 'Protection weakened the mute'),
    'V06': (1, 'Four estimates favored Voice 1'),
    'M05': (1, 'Four distinct matches'),
}


def clip(name, selection, title):
    parts, mixture, tracks, _ = load(name)
    mask = slice(None) if name == 'demo' else overlap(parts[:4])
    closest = diagnose(parts, tracks, mask)['closest']
    signals = {'original': mixture}
    scores = []
    for i in range(4):
        mixes = outputs(mixture, tracks, i)
        metrics = evaluate(parts, mixes, i, mask)
        scores.append({key: metrics[key] for key in ('current', 'protect')})
        signals[f'sample{i}'] = np.trim_zeros(parts[i])
        signals[f'estimate{i}'] = tracks[i]
        signals[f'current{i}'] = mixes['current']
        signals[f'protect{i}'] = mixes['protect']
        signals[f'ideal{i}'] = np.delete(parts, i, axis=0).sum(0)

    # Use one shared playback level for the entire scene, including quiet estimates.
    level = min(1, 0.97 / max(np.abs(audio).max() for audio in signals.values()))
    audio = {}
    for key, samples in signals.items():
        path = OUT / 'preview.wav'
        write_pcm(path, level * samples)
        audio[key] = 'data:audio/wav;base64,' + b64encode(path.read_bytes()).decode('ascii')
    return dict(title=title, selection=selection, audio=audio, scores=scores, closest=closest)


def main():
    clips = {name: clip(name, *info) for name, info in EXAMPLES.items()}
    template = (ROOT / 'demo/four_voice_player.html').read_text()
    (OUT / 'listen.html').write_text(template.replace('__CLIPS__', json.dumps(clips, allow_nan=False)))


if __name__ == '__main__':
    main()
