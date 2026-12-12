// This worker never sends audio or voice vectors to the popup.
importScripts('vendor/ort.wasm.min.js', 'speaker-tracker.js');

const FRAME = 512;
const CONTEXT = 64;
const PREVIEW = 25;   // Check known voices after 800 ms of speech
const WINDOW = 44;    // 1.408 s at 16 kHz
const STRIDE = 16;    // 512 ms between matches during speech
const SILENCE = 5;    // release after 160 ms without speech
const rate = new ort.Tensor('int64', BigInt64Array.of(16000n), []);
let vad, speaker, tracker;
let hidden, context, frames, quiet, current, speaking;

function clearSpeech() {
    frames = [];
    quiet = 0;
    current = null;
    speaking = false;
    tracker.candidate = null;
}

function resetStream() {
    hidden = new Float32Array(256);
    context = new Float32Array(CONTEXT);
    clearSpeech();
}

async function initialize() {
    tracker = new SpeakerTracker();
    resetStream();
    ort.env.wasm.wasmPaths = new URL('vendor/', self.location.href).href;
    ort.env.wasm.numThreads = 1;
    const options = { executionProviders: ['wasm'] };
    vad = await ort.InferenceSession.create('models/silero_vad.onnx', options);
    speaker = await ort.InferenceSession.create('models/redimnet_b2_vox2.onnx', options);
    postMessage({ ready: true });
}

async function speechProbability(frame) {
    // Silero v6.2 consumes the last 64 samples before each 512-sample frame.
    const samples = new Float32Array(CONTEXT + FRAME);
    samples.set(context);
    samples.set(frame, CONTEXT);
    context.set(frame.subarray(FRAME - CONTEXT));
    const result = await vad.run({
        input: new ort.Tensor('float32', samples, [1, samples.length]),
        state: new ort.Tensor('float32', hidden, [2, 1, 128]),
        sr: rate
    });
    hidden = result.stateN.data;
    return result.output.data[0];
}

async function processFrame({ frame, generation, dropped, type }) {
    if (type === 'reset') {
        tracker = new SpeakerTracker();
        resetStream();
        return;
    }
    if (dropped) resetStream();
    const speech = await speechProbability(frame) >= 0.5;
    if (speech) {
        speaking = true;
        quiet = 0;
    } else if (speaking && ++quiet >= SILENCE) {
        clearSpeech();
    }

    let matched = false;
    if (speaking) {
        frames.push(frame);
        const preview = frames.length === PREVIEW && tracker.profiles.length > 0;
        if ((preview || frames.length >= WINDOW) && speech) {
            const window = frames.slice(-WINDOW);
            const audio = new Float32Array(FRAME * window.length);
            window.forEach((chunk, i) => audio.set(chunk, i * FRAME));
            if (!preview) frames = window.slice(STRIDE);
            const result = await speaker.run({
                audio: new ort.Tensor('float32', audio, [1, 1, audio.length])
            });
            current = tracker.match(result.embs.data, preview);
            matched = true;
        }
    }
    postMessage({ generation, speaking, current, matched, count: tracker.profiles.length });
}

function failed(error) {
    postMessage({ error: String(error) });
    self.close();
}

// Keep recurrent state in order, including reset requests during a match.
let queue = initialize().catch(failed);
self.onmessage = ({ data }) => {
    queue = queue.then(() => processFrame(data)).catch(failed);
};
