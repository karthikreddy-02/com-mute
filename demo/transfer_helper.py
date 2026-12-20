"""Replay both ONNX models through the offline one-second Com-Mute helper."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np

from compare import Models, measure, write_pcm
from compare_delays import Inline, compare
from evaluate_cancel import load, score
from transfer_features import OUT, session


def run(key):
    models = Models()
    models.checker.shutdown()
    models.checker = Inline()
    if key == 'tuned':
        models.separator = session(str(OUT / 'candidate.onnx'))
    cases = []
    for name in ['demo'] + [f'test{i:02}' for i in range(18) if i % 6 < 4]:
        data = load(name)
        parts = data['parts']
        result = dict(compare(models, data['reference'], parts))['one_second']
        if name == 'demo':
            write_pcm(OUT / f'{key}.wav', result)
            demo = measure(parts, result)
        else:
            cases.append(score(parts, result))
        print(key, name, flush=True)
    return dict(demo=demo, cases=cases,
                median_target_reduction=float(np.median([-r['target_gain_db'] for r in cases])),
                median_other_loss=float(np.median([-v for r in cases for v in r['others_gain_db']])),
                median_crowd_loss=float(np.median([-r['crowd_gain_db'] for r in cases])),
                passes=sum(r['target_gain_db'] <= -15 and min(r['others_gain_db']) >= -3
                           for r in cases))


if __name__ == '__main__':
    methods = ['pretrained', 'tuned']
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = dict(zip(methods, workers.map(run, methods)))
    (OUT / 'helper.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
