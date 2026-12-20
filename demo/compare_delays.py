"""Compare the live identity rules on identical public speech and known speaker changes."""
from collections import defaultdict
from concurrent.futures import Future
import json

import numpy as np

from cancel_data import LENGTH, SOURCES, examples
from check_pairs import PAIRS
from compare import (BLOCK, RATE, ROOT, Models, VoiceFilter, db,
                     make_scene, normalize, read_pcm, upsample)
from evaluate_cancel import score
from host import LookaheadFilter, OneSecondFilter, STEP_BLOCKS

MODES = {'regular': VoiceFilter, 'lookahead': LookaheadFilter, 'one_second': OneSecondFilter}
TURN = 30 * BLOCK  # 1.2 seconds
EDGE = 6 * BLOCK   # First 240 ms after a change


class Inline:
    """Remove CPU scheduling differences. Brave tests measure real deadlines."""

    def submit(self, function, *args):
        result = Future()
        result.set_result(function(*args))
        return result


def scenes():
    pool = defaultdict(list)
    for path in sorted(SOURCES.glob('*-*.wav')):
        x = read_pcm(path)[:LENGTH]
        pool[path.stem.split('-')[0]].append(np.pad(x, (0, LENGTH - len(x))))
    crowd = read_pcm(SOURCES / 'arena.wav')
    cases = examples(pool, crowd, 18, 53, (40, 105))
    for i, (ref, parts, ids) in enumerate(cases):
        kind = ('overlap', 'overlap', 'overlap', 'overlap', 'absent', 'alone')[i % 6]
        yield kind, ref, parts, list(ids)
    for i, (enroll, target) in enumerate(PAIRS):
        other = PAIRS[(i + 1) % len(PAIRS)][1]
        ref = normalize(read_pcm(SOURCES / (enroll + '.wav'))[:LENGTH], 0.039)
        parts = np.zeros((5, 5 * TURN), 'f')
        # Alternate readers with no inserted silence. A short fade prevents clicks.
        for j in range(5):
            clip = read_pcm(SOURCES / ((target if j % 2 else other) + '.wav'))
            start = int(np.linspace(0.3 * RATE, len(clip) - TURN - 0.3 * RATE,
                                    2 if j % 2 else 3)[j // 2])
            samples = normalize(clip[start:start + TURN], 0.039)
            if len(samples) != TURN:
                raise ValueError('Short fixture')
            samples[:80] *= np.linspace(0, 1, 80)
            samples[-80:] *= np.linspace(1, 0, 80)
            parts[2 if j % 2 else 0, TURN * j:TURN * (j + 1)] = samples
        start = (10 + 6 * i) * RATE
        parts[4] = normalize(crowd[start:start + 5 * TURN], 0.009)
        yield 'switch', ref, parts, [target, other]
    parts, ref = make_scene(SOURCES)
    yield 'demo', ref[:LENGTH], parts, ['2277', '2086', '2035', '777']


def compare(models, ref, parts, *, wide=False):
    mixture = parts.sum(axis=0)
    processors = {key: cls(models, ref, wide=wide) for key, cls in MODES.items()}
    outputs = {key: [] for key in MODES}
    # Share a single frozen separator pass. Each mode gets its own copy of
    # every pre-gain block and can see only the samples in its own queue.
    def process(block):
        for key, processor in processors.items():
            # The live helper resets identity history on silence, including
            # silence while flushing the last queued estimates of a clip.
            processor.quiet_blocks = source.quiet_blocks
            if processor.quiet_blocks == STEP_BLOCKS:
                processor.reset_checks()
            voice = block.copy()
            processor.protect_other_sounds(voice)
            outputs[key].append(processor.converter.to_browser(voice))

    source = VoiceFilter(models, ref, wide=wide)
    source.protect_other_sounds = process
    pad = (OneSecondFilter.delay_blocks + 2) * BLOCK * 3
    audio = np.pad(upsample(mixture), (0, pad))
    for block in audio.reshape(-1, 3 * BLOCK):
        source.separate(source.converter.to_model(block))
    for key, processor in processors.items():
        start = processor.lag_48k
        selected = np.concatenate(outputs[key])[start:start + len(mixture) * 3:3]
        yield key, mixture - 0.94 * selected


def edge_gain(parts, output, turn):
    region = slice(TURN * turn, TURN * turn + EDGE)
    signals = parts[[2 if turn % 2 else 0, 4], region].T
    return round(db(np.linalg.lstsq(signals, output[region], rcond=None)[0][0]), 2)


def summarize(rows, name):
    def group(kind):
        return [r[name] for r in rows if r['case'] == kind]

    def median(values):
        return round(float(np.median(values)), 2)

    return dict(
        overlap_target_db=median([r['target_gain_db'] for r in group('overlap')]),
        overlap_others_db=median([g for r in group('overlap') for g in r['others_gain_db']]),
        absent_error_db=median([r['relative_error_db'] for r in group('absent')]),
        target_start_db=median([g for r in group('switch') for g in r['starts_db'][::2]]),
        other_start_db=median([g for r in group('switch') for g in r['starts_db'][1::2]]),
        demo_db=group('demo')[0]['target_gain_db'])


def main():
    models = Models()
    models.checker.shutdown()
    models.checker = Inline()
    rows = []
    for kind, ref, parts, readers in scenes():
        row = dict(case=kind, readers=readers)
        for name, output in compare(models, ref, parts):
            row[name] = score(parts, output)
            if kind == 'switch':
                row[name]['starts_db'] = [edge_gain(parts, output, j) for j in range(1, 5)]
        rows.append(row)
        print(len(rows), kind, [row[key]['target_gain_db'] for key in MODES], flush=True)
    summary = {name: summarize(rows, name) for name in MODES}
    report = dict(summary=summary, cases=rows)
    print(json.dumps(summary, indent=2))
    (ROOT / 'demo/output/delays.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
