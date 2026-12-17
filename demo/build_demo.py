"""Build one offline listening page from a scored Brave test recording."""
from base64 import b64encode
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
out = here / 'output'
scores = json.loads((out / 'brave.json').read_text())
tracks = np.load(out / 'stems.npy')
assets = {name: b64encode((out / (name + '.wav')).read_bytes()).decode('ascii')
          for name in ('reference', 'original', 'brave', 'ideal')}
# One bar per 50 ms from the known input tracks. The output sounds different
# in each mode, but the activity chart stays fixed for comparison.
peaks = np.max(np.abs(tracks.reshape(5, -1, 800)), axis=2)
bars = np.rint(100 * np.sqrt(peaks / np.max(peaks, axis=1, keepdims=True))).astype(int)
page = (here / 'player.html').read_text()
page = page.replace('__ASSETS__', json.dumps(assets, separators=(',', ':')))
page = page.replace('__BARS__', json.dumps(bars.tolist()))
page = page.replace('__LEVELS__', json.dumps(scores['gain_db_voices_1_2_3_4_crowd']))
page = page.replace('__IMPROVEMENT__', str(scores['error_improvement_db']))
(here.parent / 'docs/listen.html').write_text(page)
