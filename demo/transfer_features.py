"""Extract frozen VoxLock v2 features from the original 40 ms streaming graph."""
from concurrent.futures import ThreadPoolExecutor
import hashlib

import numpy as np
import onnx
import onnxruntime as ort

from compare import ROOT
from ovc_audio import make_set, mixture, ROOT as AUDIO

OUT = AUDIO / 'transfer'
GRAPH = ROOT / 'native/models/chunk_int8.onnx'
ENROLL = GRAPH.with_name('enroll.onnx')
HIDDEN = '/Tanh_1_output_0'
SPECTRUM = '/stft/Conv_output_0'


def graph():
    for path, checksum in [
        (GRAPH, 'c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172'),
        (ENROLL, '81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29'),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError('Expected the VoxLock v2 graphs from setup-filter.sh')
    return onnx.load(GRAPH)


def session(source):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(source, options, providers=['CPUExecutionProvider'])


class Capture:
    def __init__(self):
        model = graph()
        for name, dims in [(HIDDEN, [32, 512, None]), (SPECTRUM, [1, 514, None])]:
            model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, dims))
        self.encoder = session(str(ENROLL))
        self.net = session(model.SerializeToString())

    def run(self, ref, audio):
        if ref.shape != (48000,) or audio.ndim != 1 or len(audio) % 640:
            raise ValueError('Expected a three-second reference and whole 40 ms blocks')
        condition = dict(zip(('enroll_n', 'k', 'v'), self.encoder.run(None, {'enroll': ref[None]})))
        h = np.zeros((6, 32, 256), 'f')
        c = np.zeros_like(h)
        padded = np.pad(audio, (384, 640))
        features, spectra, frames = [], [], []
        for pos in range(0, len(audio)+640, 640):
            frame, h, c, hidden, stft = self.net.run(None, dict(
                **condition, wav=padded[None, pos:pos+1024], h=h, c=c))
            features.append(hidden)
            spectra.append(stft[0])
            frames.append(frame[0])
        return (np.concatenate(features, -1), np.concatenate(spectra, -1), np.concatenate(frames))


def cases():
    pool, noise = make_set(True)
    keys = sorted(pool)
    if set(keys) & set(make_set(False)[0]):
        raise ValueError('Reader leakage across splits')
    for split, people, count, seed, beds in [
        ('train', keys[:-2], 96, 62, noise[:-8]),
        ('valid', keys[-2:], 16, 63, noise[-8:]),
    ]:
        rng = np.random.default_rng(seed)
        data = ({k: pool[k] for k in people}, beds)
        for i in range(count):
            ref, parts, ids = mixture(data, rng, 'train' if split == 'train' else 'F')
            yield f'{split}{i:03}', ref, parts, ids
    test = make_set(False)
    rng = np.random.default_rng(812)
    for kind, count in [('F', 32), ('D', 16)]:
        for i in range(count):
            ref, parts, ids, other = mixture(test, rng, kind, second_ref=True)
            yield f'{kind}{i:02}', ref, parts, ids
            if kind == 'F':
                yield f'swap{i:02}', other, parts[[1, 0, 2]], ids[::-1]


def main():
    OUT.mkdir(exist_ok=True)
    capture = Capture()

    def prepare(case):
        name, ref, parts, ids = case
        path = OUT / f'{name}.npz'
        if path.exists():
            with np.load(path) as cache:
                if np.array_equal(cache['ref'], ref) and np.array_equal(cache['parts'], parts):
                    return name
            raise ValueError(f'Cached audio differs from requested case {name}')
        else:
            hidden, spectrum, frames = capture.run(ref, parts.sum(0))
            temp = path.with_suffix('.tmp.npz')
            np.savez(temp, features=hidden.astype('f2'), spectrum=spectrum, frames=frames,
                     parts=parts, ref=ref, readers=ids)
            temp.replace(path)
        return name

    with ThreadPoolExecutor(max_workers=2) as workers:
        for name in workers.map(prepare, cases()):
            print(name, flush=True)


if __name__ == '__main__':
    main()
