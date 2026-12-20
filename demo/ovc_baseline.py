"""Cache the live helper's offline results on exactly the OVC test mixtures."""
import argparse

import numpy as np

from compare_delays import Models, Inline, compare
from ovc_audio import RATE, make_set, mixture, workdir


def test_cases(full_data=None):
    data = make_set(False, full_data)
    rng = np.random.default_rng(812)
    for condition, count in (('F', 32), ('D', 16)):
        for i in range(count):
            ref, parts, people = mixture(data, rng, condition)
            yield f'{condition}{i:02}', ref, parts, people


def main(full_data=None, normal_reference=False):
    models = Models()
    models.checker.shutdown()
    models.checker = Inline()
    folder = workdir(full_data) / 'tests'
    folder.mkdir(exist_ok=True, parents=True)
    for name, ref, parts, people in test_cases(full_data):
        if normal_reference:
            if not name.startswith('F'):
                break
            audio = dict(compare(models, ref, parts))
            np.savez(folder / f'{name}-3s.npz', ref=ref, parts=parts,
                     regular=audio['regular'], one_second=audio['one_second'])
            print(name, flush=True)
            continue
        # The helper accepts exactly three seconds. Only give it the same two seconds of speech.
        ref = ref[:2*RATE]
        audio = dict(compare(models, np.pad(ref, (0, RATE)), parts))
        np.savez(folder / f'{name}.npz', ref=ref, parts=parts, people=people,
                 regular=audio['regular'], one_second=audio['one_second'])
        print(name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-data')
    parser.add_argument('--normal-reference', action='store_true')
    args = parser.parse_args()
    main(args.full_data, args.normal_reference)
