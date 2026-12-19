"""Compare training data and objectives with a fixed architecture and update budget."""
import json
import torch

from expand_masks import PAIRS
from neural_mask import (CACHE, Models, ROLES, SpeakerMask, evaluate, inputs, load,
                         spectrum, summary, train)

OUT = CACHE.parent / 'paired'


def readers(items):
    return {str(person) for data in items for person in data['ids']}


def features(items, models):
    rows = []
    for data in items:
        wanted = data['parts'][[0, 1, 3, 4]].sum(axis=0)
        rows.append((*inputs(data, models), torch.from_numpy(spectrum(wanted))))
    return tuple(torch.stack(column) for column in zip(*rows))


def selection_results(rows, swaps):
    # Positive gap means the selected speaker lost more than the other candidate.
    results = {}
    for name in swaps[0]:
        pairs = []
        for i, scores in swaps.items():
            a, b = rows[i]['scores'][name], scores[name]
            pairs.append([round(x['others_gain_db'][0] - x['target_gain_db'], 2)
                          for x in (a, b)])
        results[name] = {'both_directions_above_3db': sum(min(p) > 3 for p in pairs),
                         'gaps_db': pairs}
    return results


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    models = Models()
    original = [load(f'train{i:02}') for i in range(48)]
    tests = [load(f'test{i:02}') for i in range(18)]
    networks = {}

    def fit(name, batch, selective, epochs):
        print('Training', name, flush=True)
        torch.manual_seed(17)
        network = train(SpeakerMask(guided=name != 'direct'), batch, selective, epochs)
        torch.save(network.state_dict(), OUT / (name + '.pt'))
        networks[name] = network

    base = features(original, models)
    fit('control', base, False, 12)
    fit('loss_only', base, True, 12)
    extra = [load(f'paired{i:02}') for i in range(2 * PAIRS)]
    if readers(original + extra) & readers(tests):
        raise ValueError('Reader overlap between training and evaluation')
    for a, b in zip(extra[::2], extra[1::2]):
        if a['ids'][0] == b['ids'][0] or not (a['parts'][[2, 1, 0, 3, 4]] == b['parts']).all():
            raise ValueError('Expected identical sources with a different selected speaker')
    expanded = tuple(torch.cat(pair) for pair in zip(base, features(extra, models)))
    fit('data_only', expanded, False, 4)
    fit('guided', expanded, True, 4)
    fit('direct', expanded, True, 4)

    report_results(original + extra, tests, models, networks)


def report_results(training, tests, models, networks):
    results = []
    for i, data in enumerate(tests):
        other = next(item for item in tests if item['ids'][0] not in data['ids'])
        absent_voice = torch.from_numpy(models.identity(other['reference']))
        scores = evaluate(data, models, networks, absent_voice=absent_voice)
        results.append({'role': ROLES[i % 6], 'scores': scores})
    report = {'seed': 17, 'updates': 72, 'training_readers': sorted(readers(training)),
              'test_readers': sorted(readers(tests)), 'medians': summary(results), 'cases': results}
    swaps = {i: evaluate(load(f'swap{i:02}'), models, networks)
             for i in range(18) if i % 6 < 4}
    report['selection'] = selection_results(results, swaps)
    report['demo'] = evaluate(load('demo'), models, networks, listen=True, out=OUT)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['medians'], indent=2))


if __name__ == '__main__':
    main()
