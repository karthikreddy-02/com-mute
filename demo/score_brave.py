"""Align the isolated browser test capture with the known 13-second mixture."""
import json
import argparse
from pathlib import Path
import numpy as np
from compare import measure, write_pcm, lowpass

folder = Path(__file__).parent / 'output'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--lookahead', action='store_true')
name = 'lookahead' if parser.parse_args().lookahead else 'brave'
stems = np.load(folder / 'stems.npy')
full = np.fromfile(folder / (name + '.f32'), dtype='<f4')
captured = np.convolve(full, lowpass(), mode='same')[::3]
ideal = stems[[0, 1, 3, 4]].sum(axis=0)
count = len(ideal)
if len(captured) < count or not np.isfinite(captured).all():
    raise ValueError('Incomplete or invalid Brave recording')
size = 1 << (len(captured) + count - 1).bit_length()
cc = np.fft.irfft(np.fft.rfft(captured, size) * np.fft.rfft(ideal, size).conj(), size)
lag = int(np.argmax(cc[:len(captured) - count + 1]))
output = captured[lag:lag + count]
scores = measure(stems, output)
scores['capture_alignment_samples_16k'] = lag
print(json.dumps(scores, indent=2))
gains = scores['gain_db_voices_1_2_3_4_crowd']
kept = [gains[index] for index in (0, 1, 3, 4)]
if (scores['error_improvement_db'] <= 0 or gains[2] > -6
        or min(kept) - gains[2] < 3 or min(kept) < -8):
    raise SystemExit('The filter failed the four-voice comparison. Inspect the capture.')
write_pcm(folder / (name + '.wav'), output)
(folder / (name + '.json')).write_text(json.dumps(scores, indent=2) + '\n')
