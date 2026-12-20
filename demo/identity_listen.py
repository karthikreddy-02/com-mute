"""Build a local player. Keep all speech, noise and model output in demo/output."""
from base64 import b64encode
import json

import numpy as np
import soxr

from compare import RATE, write_pcm
from identity_report import Replay, rival_check
from identity_trace import OUT, examples

CLIPS = {
    'N08': ('wide', 'The other speaker gets quieter than the selected speaker.'),
    'N20': ('legacy', 'Listen for the other voice returning with the new check.'),
    'S13': ('wide', 'VoxLock includes two voices in one estimate. Both checks accept it.'),
    'D12': ('legacy', 'The selected speaker is absent. Listen for changes to the remaining voice.'),
}


def clip(name, ref, parts):
    mode, note = CLIPS[name]
    source = soxr.resample(parts.sum(0), RATE, 48000, quality='HQ')
    with np.load(OUT / f'{name}-{mode}.npz', allow_pickle=False) as data:
        r = Replay(ref, source, parts, data['raw'], mode == 'wide')
        target, other, extra, current = data['checks'][:r.decisions].T
    proposal = rival_check(target, np.maximum(other, extra), current)
    signals = [ref, source[::3], r.estimate(), source[::3] - 0.94 * r.estimate(current),
               source[::3] - 0.94 * r.estimate(proposal), parts[1:].sum(0)]
    audio = []
    for index, samples in enumerate(signals):
        path = OUT / f'{name}-{index}.wav'
        write_pcm(path, samples)
        audio.append('data:audio/wav;base64,' + b64encode(path.read_bytes()).decode('ascii'))
    return dict(mode='Wider filter' if mode == 'wide' else 'Default filter', note=note, audio=audio,
                changes=(proposal < current).tolist(), scores=[r.render(current), r.render(proposal)])


def main():
    cases = {name: clip(name, ref, parts) for name, ref, parts, _, _ in examples() if name in CLIPS}
    ordered = {k: cases[k] for k in CLIPS}
    template = (OUT.parents[1] / 'identity_player.html').read_text()
    (OUT / 'listen.html').write_text(template.replace('__CLIPS__', json.dumps(ordered, allow_nan=False)))


if __name__ == '__main__':
    main()
