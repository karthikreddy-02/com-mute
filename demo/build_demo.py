"""Build a standalone comparison from a Brave capture or the offline experiment."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
out = here / 'output'
parser = argparse.ArgumentParser(description=__doc__)
options = parser.add_mutually_exclusive_group()
options.add_argument('--pipeline', action='store_true', help='Compare the two Brave audio converters')
options.add_argument('--transfer', action='store_true', help='Compare VoxLock before and after tuning')
options.add_argument('--ovc', action='store_true', help='Compare the OVC pilot and the regular filter')
options.add_argument('--paired', action='store_true', help='Compare the paired training experiment')
options.add_argument('--neural', action='store_true', help='Compare the offline neural masks')
options.add_argument('--cancel', action='store_true', help='Compare the offline cancellation experiments')
options.add_argument('--lookahead', action='store_true', help='Include the Brave lookahead recording')
options.add_argument('--one-second', action='store_true', help='Compare both Brave playback delays')
args = parser.parse_args()
experiment = args.cancel
folder = out / 'cancel' if experiment else out
if args.pipeline:
    folder = out / 'pipeline'
    modes = {
        'legacy': ('Previous filter', 'Listen for Voice 2 when Voice 3 starts talking.'),
        'wide': ('Wider filter', 'Listen for words from Voice 3 and changes to Voice 2.'),
    }
    scores = {key: json.loads((folder / (key + '.json')).read_text()) for key in modes}
    method = ('Brave played the same recording twice with a one-second delay. '
              'Each run learned the voices separately. We changed the audio conversion and kept the VoxLock weights. '
              'We aligned both recordings and converted them to 16 kHz mono.')
    result = 'Select First overlap. Switch between Previous filter and Wider filter while Voice 2 speaks.'
elif args.transfer:
    folder = out / 'transfer'
    results = json.loads((folder / 'helper.json').read_text())
    scores = {key: value['demo'] for key, value in results.items()}
    modes = {
        'pretrained': ('Pretrained', 'The original VoxLock model estimates Voice 3.'),
        'tuned': ('Fine-tuned', 'The same model uses five updated mask projections.'),
    }
    method = ('We ran both models offline with the same three-second reference and one-second helper settings. '
              'The fine-tuning objective also removes background noise. The ideal mix below keeps the crowd.')
    result = 'Compare Pretrained and Fine-tuned when Voices 2 and 3 overlap. Listen for changes to the crowd.'
elif args.ovc:
    folder = out / 'ovc/run-512'
    scores = json.loads((folder / 'report.json').read_text())['project']['demo']
    modes = {
        'regular': ('Regular', 'The Mac helper uses three seconds of reference audio.'),
        'ovc': ('OVC pilot', 'We trained the model for 512 updates. Listen for changes to every voice.'),
    }
    method = ('This separate listening test uses four readers and a crowd. The OVC model uses the first two '
              'seconds of the reference. Its training target excludes the crowd. The ideal Com-Mute mix keeps it.')
    result = 'Switch between Regular and OVC pilot during the first overlap. Listen to both Voice 2 and Voice 3.'
elif args.paired:
    folder = out / 'paired'
    scores = json.loads((folder / 'report.json').read_text())['demo']
    modes = {
        'regular': ('Regular', 'The Mac helper uses its regular voice checks.'),
        'control': ('Control', 'The guided network uses the original training data and objective.'),
        'guided': ('Paired', 'The guided network uses more training examples and the new objective.'),
    }
    method = ('Both guided networks use VoxLock. We trained each network for 72 updates. '
              'We ran all three filters offline with a separate sample of Voice 3.')
    result = 'Switch between Control and Paired. Listen for changes to Voice 3 and overlapping voices.'
elif args.neural:
    folder = out / 'neural'
    scores = json.loads((folder / 'report.json').read_text())['demo']
    modes = {
        'regular': ('Regular', 'The Mac helper subtracts the selected voice estimate.'),
        'direct': ('Direct', 'The network uses the mixed audio and the selected voice profile.'),
        'guided': ('Guided', 'A second network also uses the VoxLock voice estimate.'),
    }
    method = ('We trained both networks on eight other readers. We ran all three filters offline. '
              'The results do not measure browser latency.')
    result = 'Compare Direct and Guided with Regular. Listen for Voice 3 and changes to the other speakers.'
elif experiment:
    scores = json.loads((folder / 'report.json').read_text())['demo']
    modes = {
        'current': ('Current', 'The current Mac helper estimates Voice 3 and subtracts that estimate.'),
        'subtract_preview': ('Lookahead', 'Subtraction checks the voice using up to 640 ms of upcoming speech.'),
        'preview': ('Trained', 'A trained filter uses the same 640 ms check to estimate what should remain.'),
    }
    method = ('We ran the Mac helper and two experiments offline on the same input. '
              'Every filter starts with the same voice estimate. Lookahead and Trained use a longer voice check. '
              'We trained the new filter on eight different readers. These clips do not measure browser latency.')
    result = 'Switch between Current, Lookahead and Trained during the first overlap. Listen for Voice 2 and the crowd.'
else:
    scores = {'brave': json.loads((out / 'brave.json').read_text())}
    modes = {'brave': ('Brave filter', 'The extension reduced Voice 3 in Brave. Listen for changes to Voice 2 and the crowd.')}
    method = ('Brave played one combined track. We recorded the extension output, aligned it with the original '
              'and converted it to 16 kHz mono.')
    result = 'Switch between Original and Brave filter to hear how much of Voice 3 remains.'
    if args.lookahead or args.one_second:
        scores['lookahead'] = json.loads((out / 'lookahead.json').read_text())
        modes = {
            'brave': ('Regular', 'Brave ran the standard filter with a 128 ms audio buffer.'),
            'lookahead': ('Lookahead', 'Brave checked the voice using up to 640 ms of upcoming sound.'),
        }
        method = ('We recorded both modes separately inside Brave. Each run learned the voices again. '
                  'We aligned the audio to remove the playback delays and converted it to 16 kHz mono.')
        result = 'Switch between Regular and Lookahead while Voice 3 overlaps the other readers.'
        if args.one_second:
            scores['one_second'] = json.loads((out / 'one_second.json').read_text())
            modes['lookahead'] = ('0.77 seconds', 'The 0.77-second delay checks the selected voice every 320 ms.')
            modes['one_second'] = ('1 second', 'The one-second delay checks the selected voice every 80 ms.')
            method = ('Brave learned the voices separately for each recording. '
                      'We aligned the recordings so you can switch delays without skipping words. '
                      'We converted each recording to 16 kHz mono.')
            result = 'Compare the two delays. Listen for any words from Voice 3 and changes to Voice 2.'

modes = {
    'original': ('Original', 'Listen for the orange track. Voice 3 enters after 1.7 seconds.'),
    **modes,
    'ideal': ('Ideal', 'We left Voice 3 out of this mix. This is the goal for the filter.'),
}
tracks = np.load(out / 'stems.npy')
if experiment or args.neural or args.paired or args.ovc or args.transfer:
    with np.load(out / 'cancel' / 'demo.npz') as demo:
        if not np.array_equal(tracks, demo['parts']):
            raise ValueError('The listening test and the experiment used different mixtures.')
levels = {name: scores[name]['gain_db_voices_1_2_3_4_crowd'] for name in modes if name in scores}
levels.update(original=[0]*5, ideal=[0, 0, None, 0, 0])
assets = {}
for name in ('reference', *modes):
    directory = out if name in ('reference', 'original', 'ideal') else folder
    assets[name] = b64encode((directory / (name + '.wav')).read_bytes()).decode('ascii')
# One bar per 50 ms from the original tracks. Keep these fixed for comparison.
peaks = np.max(np.abs(tracks.reshape(5, -1, 800)), axis=2)
bars = np.rint(100 * np.sqrt(peaks / np.max(peaks, axis=1, keepdims=True))).astype(int)
page = (here / 'player.html').read_text()
page = page.replace('__MODES__', json.dumps(modes))
page = page.replace('__BARS__', json.dumps(bars.tolist()))
page = page.replace('__LEVELS__', json.dumps(levels))
page = page.replace('__METHOD__', method).replace('__RESULT__', result)
page = page.replace('__ASSETS__', json.dumps(assets, separators=(',', ':')))
filename = 'cancellation.html' if experiment else 'listen.html'
if args.pipeline:
    filename = 'pipeline.html'
elif args.transfer:
    filename = 'transfer.html'
elif args.ovc:
    filename = 'ovc.html'
elif args.paired:
    filename = 'paired.html'
elif args.neural:
    filename = 'neural.html'
(here.parent / 'docs' / filename).write_text(page)
