"""Offline, supervised reconstruction of the mix excluding a selected voice.

VoxLock remains frozen. A learned complex mask maps each frequency bin of
the original audio directly to the wanted mix. No separated tracks or
reference output are available to predict().
"""
import numpy as np
from compare import RATE

N = 512
HOP = 128
WINDOW = np.hanning(N).astype('f')
STEP = int(0.32 * RATE)
CONTEXT = 3 * STEP
RATIO_BINS = 32
PHASE_BINS = 24
LOCAL = RATIO_BINS * PHASE_BINS
GROUPS = 4 * 4


def spectrum(audio):
    padded = np.pad(audio, (N, N))
    frames = np.lib.stride_tricks.sliding_window_view(padded, N)[::HOP]
    return np.fft.rfft(frames * WINDOW)


def reconstruct(frames, length):
    waves = np.fft.irfft(frames, n=N) * WINDOW
    audio = np.zeros(length + N * 2, 'f')
    weight = np.zeros_like(audio)
    for i, wave in enumerate(waves):
        sl = slice(i * HOP, i * HOP + N)
        audio[sl] += wave
        weight[sl] += WINDOW ** 2
    return audio[N:N+length] / weight[N:N+length]


def identity_scores(models, reference, estimate, future):
    # One decision per 320 ms. "future" is the maximum extra context for
    # this check, measured from the start of each decision interval.
    if future not in (0, 2 * STEP):
        raise ValueError('Expected 0 or 640 ms of future audio')
    target = models.identity(reference)
    scores = []
    for start in range(0, len(estimate), STEP):
        end = min(len(estimate), start + future)
        segment = estimate[max(0, end - CONTEXT):end]
        if not len(segment):
            scores.append(0.15)  # no earlier evidence on the first block
        elif np.mean(segment ** 2) < 1e-9:
            scores.append(0.0)
        else:
            scores.append(float(models.identity(segment) @ target))
    return np.array(scores)


def features(mixture, estimate, scores):
    x, v = spectrum(mixture), spectrum(estimate)
    power, voice = np.abs(x), np.abs(v)
    # Magnitude ratio and relative phase describe the local relationship
    # between the recording and VoxLock's imperfect speaker estimate.
    ratio = voice / (power + voice + 1e-7)
    angle = np.angle(v * x.conj()) / (2 * np.pi)
    r = np.minimum((ratio * RATIO_BINS).astype(int), RATIO_BINS - 1)
    p = np.rint(angle * PHASE_BINS).astype(int) % PHASE_BINS
    local = r * PHASE_BINS + p
    strength = np.sum(voice ** 2, axis=1) / (np.sum(power ** 2, axis=1) + 1e-8)
    centers = np.clip(np.arange(len(x)) * HOP - N // 2, 0, len(mixture) - 1)
    identity = scores[centers // STEP]
    group = (4 * np.digitize(identity, [0.08, 0.2, 0.4])
             + np.digitize(strength, [0.03, 0.3, 0.76]))
    return x, local + LOCAL * group[:, None]


class Mask:
    """Fit a complex gain per group by least squares against the wanted audio."""

    def __init__(self):
        self.numerator = np.zeros(LOCAL * GROUPS, dtype=np.complex128)
        self.energy = np.zeros(LOCAL * GROUPS)
        self.gains = None

    def fit_one(self, mixture, estimate, scores, wanted):
        x, index = features(mixture, estimate, scores)
        product = spectrum(wanted) * x.conj()

        def total(values):
            return np.bincount(index.ravel(), weights=values.ravel(), minlength=self.energy.size)

        self.numerator += total(product.real) + 1j * total(product.imag)
        self.energy += total(np.abs(x) ** 2)

    def finish(self):
        # Borrow strength across similar bins when a speaker/level group
        # lacks observations. For a completely unseen bin, keep the input.
        def pool(values):
            return values.reshape(GROUPS, LOCAL).sum(axis=0)

        prior = (pool(self.numerator) + 1.e-6) / (pool(self.energy) + 1.e-6)
        weight = self.energy.sum() / self.energy.size * 0.015
        if not weight:
            raise ValueError('No training audio')
        gains = (self.numerator + weight * np.tile(prior, GROUPS)) / (self.energy + weight)
        self.gains = (gains / np.maximum(1.0, np.abs(gains) / 1.25)).astype('complex64')

    def predict(self, mixture, estimate, scores):
        if self.gains is None:
            raise ValueError('Fit the mask before prediction')
        x, index = features(mixture, estimate, scores)
        return reconstruct(x * self.gains[index], len(mixture))
