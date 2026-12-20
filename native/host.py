"""Local Com-Mute filter. One process per selection. No files or network for audio."""
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import sys

import numpy as np
import onnxruntime as ort

# Brave starts this script in isolated Python mode. Only load our sibling.
if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_cc

MODELS = Path(__file__).resolve().parent / 'models'
RATE = 16000
BLOCK = 640  # 40 ms at 16 kHz. The browser sends 3x this at 48 kHz.
HOP = 128
WINDOW = 512
OVERLAP = WINDOW - HOP
STEP_BLOCKS = 8  # One identity decision per 320 ms
FUTURE_BLOCKS = 2 * STEP_BLOCKS


def lowpass(wide=False):
    if wide:
        # Keep speech through 7.6 kHz. One hop of delay in each direction
        # puts the separator and converters together at exactly 40 ms.
        half = 3 * HOP
        window = np.kaiser(2 * half + 1, 8.6)
        cutoff = 7800
    else:
        # Preserve the original response and timing for existing sessions.
        half, window, cutoff = 30, np.hanning(61), 7400
    kernel = np.sinc(2 * cutoff / 48000 * np.arange(-half, half + 1)) * window
    return (kernel / kernel.sum()).astype('f')


class AudioConverter:
    """Keep each direction on the browser clock, including across block boundaries."""

    def __init__(self, wide=False):
        self.kernel = lowpass(wide)
        self.down = np.zeros(len(self.kernel) - 1, 'f')
        self.up = np.zeros_like(self.down)
        # Each symmetric filter delays audio by half its order at 48 kHz.
        self.lag = len(self.kernel) - 1

    def to_model(self, mono):
        if mono.shape != (BLOCK * 3,) or not np.isfinite(mono).all():
            raise ValueError('Invalid input block')
        full = np.concatenate((self.down, mono))
        self.down[:] = full[-self.lag:]
        return np.convolve(full, self.kernel, mode='valid')[::3]

    def to_browser(self, selected):
        if selected.shape != (BLOCK,):
            raise ValueError('Invalid voice block')
        expanded = np.zeros(BLOCK * 3, 'f')
        expanded[::3] = selected * 3
        full = np.concatenate((self.up, expanded))
        self.up[:] = full[-self.lag:]
        estimate = np.convolve(full, self.kernel, mode='valid')
        if not np.isfinite(estimate).all():
            raise ValueError('Invalid model output')
        return estimate


class Models:
    def __init__(self, directory=MODELS):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        def load(filename):
            path = directory / filename
            if filename == 'redimnet_b2_vox2.onnx' and not path.exists():
                path = directory.parent.parent / 'extension/models' / filename
            return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])

        self.checker = ThreadPoolExecutor(max_workers=1)
        self.encoder = load('enroll.onnx')
        self.separator = load('chunk_int8.onnx')
        self.verifier = load('redimnet_b2_vox2.onnx')

    def identity(self, samples):
        vector = self.verifier.run(None, {'audio': samples.reshape(1, 1, -1)})[0].ravel()
        return vector / max(float(np.linalg.norm(vector)), 1e-8)


class VoiceFilter:
    """Estimate one voice from a mixture with only past and current samples."""

    delay_blocks = 0

    def __init__(self, models, reference, *, wide=False):
        if reference.shape != (3 * RATE,) or not np.isfinite(reference).all():
            raise ValueError('Expected three seconds of mono speech')
        if np.mean(reference ** 2) < 1e-9:
            raise ValueError('Silent reference')
        features = models.encoder.run(None, {'enroll': reference[None].astype('f')})
        self.condition = dict(zip(('enroll_n', 'k', 'v'), features))
        self.model = models.separator
        self.models = models
        self.target = models.identity(reference)
        self.reference_power = max(float(np.mean(reference ** 2)), 1e-9)
        self.recent = np.zeros(BLOCK * 16, 'f')
        self.blocks = 0
        self.pending = None
        self.confidence = 1.0
        self.gain = 1.0
        self.h = np.zeros((6, 32, 256), 'f')
        self.c = np.zeros_like(self.h)
        self.previous = np.zeros(OVERLAP, 'f')
        self.tail = np.zeros(OVERLAP, 'f')
        self.converter = AudioConverter(wide)
        self.quiet_blocks = 0

    @property
    def lag_48k(self):
        return self.converter.lag + 3 * OVERLAP + self.delay_blocks * 3 * BLOCK

    def reset_context(self):
        # Drop the previous scene's speaker dynamics, not the enrolled voice.
        # Leave the sample clock and any delayed audio in place.
        self.h.fill(0)
        self.c.fill(0)
        self.previous.fill(0)
        self.tail.fill(0)
        self.reset_checks()

    def reset_checks(self):
        self.blocks = 0
        self.recent.fill(0)
        if self.pending:
            self.pending.cancel()
            self.pending = None
        self.confidence = self.gain = 1.0

    def protect_other_sounds(self, voice):
        # Limit subtraction for faint estimates and likely speaker swaps.
        # These thresholds are heuristics, not calibrated probabilities.
        if self.quiet_blocks >= STEP_BLOCKS:
            # Start the next speaker check with speech, not a window of silence.
            return
        self.recent[:-BLOCK] = self.recent[BLOCK:]
        self.recent[-BLOCK:] = voice
        self.blocks += 1
        # Recheck in parallel so this optional work cannot block live playback.
        if self.pending is not None and self.pending.done():
            similarity = self.pending.result() @ self.target
            self.confidence = float(np.clip((similarity - 0.03) / 0.12, 0.2, 1.0))
            self.pending = None
        if self.blocks >= FUTURE_BLOCKS and self.blocks % STEP_BLOCKS == 0 and self.pending is None:
            if np.mean(self.recent ** 2) > 0.12 * self.reference_power:
                self.pending = self.models.checker.submit(self.models.identity, self.recent.copy())
            else:
                self.confidence = 1.0
        self.apply_gain(voice)

    def apply_gain(self, voice):
        relative_rms = np.sqrt(np.mean(voice ** 2) / self.reference_power)
        gain = self.confidence * np.clip((relative_rms - 0.07) / 0.24, 0.14, 1)
        ramp = np.linspace(self.gain, gain, 128, dtype='f')
        self.gain = float(gain)
        voice[:128] *= ramp
        voice[128:] *= gain

    def estimate(self, mono):
        audio = self.converter.to_model(mono)
        return self.converter.to_browser(self.separate(audio))

    def separate(self, audio):
        """Process one 16 kHz block. The browser subtracts the returned voice."""
        if audio.shape != (BLOCK,) or not np.isfinite(audio).all():
            raise ValueError('Invalid model input')
        self.quiet_blocks = self.quiet_blocks + 1 if np.mean(audio ** 2) < 1e-8 else 0
        if self.quiet_blocks == STEP_BLOCKS:
            self.reset_context()
        window = np.concatenate((self.previous, audio))
        self.previous = window[-OVERLAP:]
        # VoxLock v2 returns windowed frames at about -2x input scale.
        # Four overlapping squared Hann windows sum to 1.5.
        voice = np.zeros_like(window)
        voice[:OVERLAP] = self.tail
        if self.quiet_blocks < STEP_BLOCKS:
            frames, self.h, self.c = self.model.run(None, {
                **self.condition, 'wav': window[None], 'h': self.h, 'c': self.c
            })
            for i, frame in enumerate(frames[0]):
                offset = i * HOP
                voice[offset:offset + WINDOW] -= frame / 3
        self.tail = voice[BLOCK:]

        self.protect_other_sounds(voice[:BLOCK])
        # This block is already delayed, verified and gain-adjusted. Neither
        # the captioner nor the strict mute needs the original soundtrack.
        self.selected = voice[:BLOCK]
        self.detected = bool(np.mean(self.selected ** 2) > self.reference_power * 0.012)
        return self.selected


class LookaheadFilter(VoiceFilter):
    """Keep 640 ms of estimates before applying the speaker check."""

    delay_blocks = FUTURE_BLOCKS
    future_blocks = FUTURE_BLOCKS
    check_step = STEP_BLOCKS

    def __init__(self, models, reference, *, wide=False):
        super().__init__(models, reference, wide=wide)
        self.history = deque(maxlen=STEP_BLOCKS + self.future_blocks)
        self.waiting = deque()

    def reset_checks(self):
        # The pending check belongs to audio still in the delay queue.
        # Keep that decision and clock, but start a fresh identity window.
        self.history.clear()

    def check_identity(self, segment):
        if np.mean(segment ** 2) < 1e-9:
            return 0.2
        similarity = self.models.identity(segment) @ self.target
        return float(np.clip((similarity - 0.03) / 0.12, 0.2, 1.0))

    def check_window(self, start):
        return np.concatenate(self.history)

    def protect_other_sounds(self, voice):
        # The identity window ends future_blocks after the interval starts.
        # It includes up to 320 ms before that interval. Keep raw history
        # separate from the amplitude ramp applied to the delayed output.
        raw = voice.copy()
        self.history.append(raw)
        self.waiting.append(raw)
        self.blocks += 1
        if len(self.waiting) > self.delay_blocks:
            if self.pending is not None and self.blocks >= self.pending_at:
                # A slow identity check must not stall separation. Keep a
                # conservative gain until this interval's score is ready.
                if self.pending.done():
                    self.confidence = self.pending.result()
                    self.pending = None
                else:
                    self.confidence = 0.2
            voice[:] = self.waiting.popleft()
            self.apply_gain(voice)
        else:
            voice.fill(0)
        start = self.blocks - self.future_blocks
        if start >= 0 and start % self.check_step == 0:
            if self.pending is not None:
                self.pending.cancel()
            # A fast result must not change the previous decision interval.
            self.pending_at = start + self.delay_blocks + 1
            self.pending = self.models.checker.submit(self.check_identity, self.check_window(start))


class OneSecondFilter(LookaheadFilter):
    """Use 800 ms of upcoming speech and make a new decision every 80 ms.

    The 21-block queue delays estimates by 840 ms. The browser reserves the
    remaining 160 ms for audio capture, transport, processing and playback.
    Submit the check on block 20 for playback of block 1 on block 22.
    """
    delay_blocks = 21
    future_blocks = 20
    check_step = 2

    def __init__(self, models, reference, *, wide=False):
        super().__init__(models, reference, wide=wide)
        self.cuts = deque()

    def reset_checks(self):
        # A swipe or silence can occur while the last word is still queued.
        # Check each decision against its own clip, even across rapid swipes.
        if not self.cuts or self.cuts[-1] != self.blocks:
            self.cuts.append(self.blocks)

    def check_window(self, start):
        first = self.blocks - len(self.history)
        while self.cuts and self.cuts[0] <= first:
            self.cuts.popleft()
        left, right = first, self.blocks
        for cut in self.cuts:
            if cut <= start:
                left = cut
            else:
                right = cut
                break
        return np.concatenate(list(self.history)[left - first:right - first])

    def short_release(self):
        # Shorten the strict mute only when the following 240 ms contain
        # little of the estimated speaker. Keep bridging pauses within words.
        return self.detected and all(
            np.mean(self.waiting[i] ** 2) < 0.03 * self.reference_power for i in range(6))


def send(message):
    data = json.dumps(message, separators=(',', ':')).encode()
    sys.stdout.buffer.write(struct.pack('=I', len(data)) + data)
    sys.stdout.buffer.flush()


def receive():
    header = sys.stdin.buffer.read(4)
    if not header:
        return None
    size, = struct.unpack('=I', header)
    if size > 300000:
        raise ValueError('Message too large')
    return json.loads(sys.stdin.buffer.read(size))


def serve():
    send({'type': 'connected'})
    processor = None
    captions = None
    cc_available = voice_cc.available()
    skip_cc = 0
    expected = 0
    while (message := receive()) is not None:
        pcm = np.frombuffer(base64.b64decode(message['pcm'], validate=True), dtype='<f4')
        if processor is None and message['type'] == 'enroll':
            ahead = message.get('lookahead') is True
            delayed = OneSecondFilter if message.get('lookaheadMs') == 1000 else LookaheadFilter
            wide = message.get('wide') is True
            processor = (delayed if ahead else VoiceFilter)(Models(), pcm, wide=wide)
            send({'type': 'ready', 'lag': processor.lag_48k, 'lookahead': ahead,
                  'voiceCC': cc_available, 'strict': True, 'wide': wide})
        elif processor and message['type'] == 'audio' and message['seq'] == expected:
            if message.get('newClip') is True:
                processor.reset_context()
                skip_cc = processor.delay_blocks + 1
            estimate = processor.estimate(pcm)
            payload = base64.b64encode(estimate.astype('<f4').tobytes()).decode('ascii')
            reply = {'type': 'estimate', 'seq': expected, 'pcm': payload,
                     'detected': processor.detected}
            if isinstance(processor, OneSecondFilter):
                reply['shortRelease'] = processor.short_release()
            epoch = message.get('cc', 0)
            if skip_cc:
                epoch = 0
                skip_cc -= 1
            if cc_available and (epoch or captions is not None):
                try:
                    if captions is None:
                        captions = voice_cc.VoiceCaptions(processor)
                    text = captions.update(epoch, processor.selected, processor.detected)
                    if text:
                        reply.update(cc=epoch, caption=text)
                except Exception as error:
                    # A caption failure must never disconnect the audio stream.
                    cc_available = False
                    reply.update(cc=epoch, ccError=type(error).__name__)
            send(reply)
            expected += 1
        else:
            raise ValueError('Unexpected command or missing audio')


if __name__ == '__main__':
    try:
        serve()
    except BrokenPipeError:
        pass
    except Exception:
        send({'type': 'error'})
        sys.exit(1)
