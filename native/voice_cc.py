"""Transcribe short extracts of the selected voice without blocking playback."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import subprocess
import wave

import numpy as np

MODEL = Path(__file__).resolve().parent / 'models' / 'ggml-base.en.bin'
CLI = os.environ.get('COM_MUTE_WHISPER')


def available():
    return bool(CLI and Path(CLI).is_file() and MODEL.is_file())


def caption_text(raw):
    words = raw.split()
    if not words or words[0].startswith(('[', '(')) or not any(c.isalpha() for c in raw):
        return ''
    # On a cut-off phrase the model can repeat the same sentence in a loop.
    # No request here contains more than four seconds of audio.
    if len(words) > 24:
        keys = [word.lower().strip('.,!?"') for word in words]
        for start in range(4, min(len(keys) - 3, 25)):
            if keys[start:start + 4] in [keys[i:i + 4] for i in range(start - 3)]:
                return ' '.join(words[:start])
    return ' '.join(words[:24])[:200]


def transcribe(samples):
    # Pass PCM through a pipe. With stdin as input, whisper-cli needs an
    # explicit output prefix to print the transcript. No file formats enabled.
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as stream:
        stream.setparams((1, 2, 16000, 0, 'NONE', ''))
        stream.writeframes((np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes())
    result = subprocess.run(
        [CLI, '-m', str(MODEL), '-ng', '-t', '3', '-bo', '3', '-bs', '3', '-ac', '448',
         '-nt', '-np', '-nf', '-of', os.devnull, '-f', '-'],
        # The Homebrew build can initialize Metal before parsing -ng. Avoid
        # starting its shader compiler inside the browser's helper process.
        env={**os.environ, 'GGML_METAL_DEVICES': '0'},
        input=buffer.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        check=True, timeout=7)
    return caption_text(result.stdout.decode('utf-8', errors='replace'))


class VoiceCaptions:
    def __init__(self, processor):
        self.processor = processor
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.epoch = 0
        self.reset()

    def reset(self):
        self.lead = deque(maxlen=4)
        self.frames = []
        self.voiced = self.quiet = 0

    def recognize(self, frames):
        # A second check over the whole phrase rejects short speaker swaps.
        samples = np.concatenate(frames)
        if self.processor.models.identity(samples) @ self.processor.target < 0.30:
            return ''
        return transcribe(samples)

    def update(self, epoch, frame, detected):
        if epoch != self.epoch:
            self.reset()
            self.epoch = epoch
        result = None
        if self.pending and self.pending.done():
            task, self.pending = self.pending, None
            if epoch and self.submitted == epoch:
                result = task.result()
        if not epoch:
            return None
        if not self.frames and not detected:
            self.lead.append(frame)
            return result
        if not self.frames:
            self.frames.extend(self.lead)
        self.frames.append(frame)
        self.voiced += int(detected)
        self.quiet = 0 if detected else self.quiet + 1
        # 40 ms per frame. Prefer phrase boundaries, with a four-second cap.
        if len(self.frames) >= 100 or self.quiet >= 10:
            if self.voiced >= 8 and self.pending is None:
                self.submitted = epoch
                self.pending = self.pool.submit(self.recognize, self.frames)
            self.reset()
        return result
