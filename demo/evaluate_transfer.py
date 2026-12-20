"""Compare selected and opposite voice prompts on identical, held-out overlap clips."""
import json

import numpy as np
import torch

from evaluate_ovc import metrics, overlap_samples, summarize
from transfer_head import OUT, MaskHead, batch, synthesize


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(2)
    tuned = MaskHead()
    tuned.load_state_dict(torch.load(OUT / 'candidate.pt', map_location='cpu', weights_only=True))
    nets = {'pretrained': MaskHead(), 'tuned': tuned}
    train = json.loads((OUT / 'training.json').read_text())
    people = set()
    rows = []
    max_error = 0
    for condition, count in [('F', 32), ('D', 16)]:
        for i in range(count):
            name = f'{condition}{i:02}'
            names = [name, f'swap{i:02}'] if condition == 'F' else [name]
            with np.load(OUT / f'{name}.npz') as item:
                people.update(item['readers'].tolist())
            x, spectrum, parts, original = batch(names)
            if condition == 'F':
                torch.testing.assert_close(parts[0], parts[1, [1, 0, 2]], rtol=0, atol=0)
            mix = parts.sum(1)
            outputs = {'input': mix}
            for key, head in nets.items():
                outputs[key] = mix - synthesize(head(x, spectrum), mix.size(-1))
            reference = mix - synthesize(original, mix.size(-1))
            max_error = max(max_error, float((reference - outputs['pretrained']).abs().max()))
            clean = parts[0].numpy()
            row = dict(case=name, condition=condition, scores={})
            for key, output in outputs.items():
                row['scores'][key] = metrics(clean, output[0].numpy())
            if condition == 'F':
                both = overlap_samples(clean)
                row['seconds'] = float(both.sum()) / 16000
                row['both'] = {}
                row['swapped'] = {}
                for key, output in outputs.items():
                    row['both'][key] = metrics(clean[:, both], output[0].numpy()[both])
                    row['swapped'][key] = metrics(parts[1].numpy()[:, both], output[1].numpy()[both])
            rows.append(row)
    if people & (set(train['train_ids']) | set(train['valid_ids'])):
        raise ValueError('Held-out voice in training or validation set')
    if max_error > 0.001:
        raise ValueError(f'Head does not match VoxLock within 0.001 amplitude: {max_error}')
    overlap = [row for row in rows if row['condition'] == 'F']
    sim = summarize([dict(condition='F', scores=row['both']) for row in overlap])['F']
    for key in nets:
        def passed(row):
            return all(row[direction][key]['target_reduction'] - row[direction][key]['other_loss'] > 3
                       for direction in ('both', 'swapped'))
        sim[key]['two_way_selection'] = sum(passed(row) for row in overlap)
    details = dict(training=train, test_readers=sorted(people), max_pretrained_difference=max_error,
                   overlap_seconds=round(sum(r['seconds'] for r in overlap), 2), simultaneous=sim,
                   whole_clips=summarize(rows), cases=rows)
    (OUT / 'scores.json').write_text(json.dumps(details, indent=2, allow_nan=False) + '\n')
    print(json.dumps(sim, indent=2))


if __name__ == '__main__':
    evaluate()
