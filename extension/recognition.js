// This worker never sends audio or voice vectors to the popup.
importScripts('vendor/ort.wasm.min.js', 'speaker-tracker.js');

const FRAME = 512;
const CONTEXT = 64;
const PREVIEW = 25;   // Check known voices after 800 ms of speech
const WINDOW = 44;    // 1.408 s at 16 kHz
const STRIDE = 16;    // 512 ms between matches during speech
const SILENCE = 5;    // release after 160 ms without speech
const BREAK = 12;     // keep the window across pauses shorter than 384 ms
const rate = new ort.Tensor('int64', BigInt64Array.of(16000n), []);
let vad, speaker, tracker;
let hidden, context, frames, quiet, current, speaking;

// Keep the longest run of matching windows for each voice, capped at 3 s.
// Reuse only the new part of overlapping windows. Clear on reset or Stop.
const references = new Map();
let run;

function saveReference(id, audio, fresh = STRIDE * FRAME) {
    if (!id) {
        run = null;
        return;
    }
    if (run?.id !== id) {
        run = { id, audio };
    } else if (run.audio.length < 48000) {
        const length = Math.min(48000, run.audio.length + fresh);
        const joined = new Float32Array(length);
        joined.set(run.audio);
        joined.set(audio.subarray(audio.length - fresh,
            audio.length - fresh + length - run.audio.length), run.audio.length);
        run.audio = joined;
    }
    if (run.audio.length > (references.get(id)?.length || 0)) references.set(id, run.audio);
}

function clearSpeech() {
    run = null;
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

async function processFrame({ frame, generation, dropped, type, id }) {
    if (type === 'reference') {
        const ref = references.get(id);
        if (!ref) return postMessage({ reference: null, id });
        const reference = new Float32Array(48000);
        for (let i = 0; i < reference.length; i++) reference[i] = ref[i % ref.length];
        postMessage({ reference, id }, [reference.buffer]);
        return;
    }
    if (type === 'reset') {
        references.clear();
        tracker = new SpeakerTracker();
        resetStream();
        return;
    }
    if (dropped) resetStream();
    const speech = await speechProbability(frame) >= 0.5;
    if (speech) {
        speaking = true;
        quiet = 0;
    } else if (frames.length) {
        quiet++;
        if (quiet >= BREAK) clearSpeech();
        else if (quiet >= SILENCE) {
            speaking = false;
            current = null;
        }
    }

    let matched = false;
    if (speaking || frames.length) {
        frames.push(frame);
        const preview = frames.length === PREVIEW && tracker.profiles.length > 0;
        if ((preview || frames.length >= WINDOW) && speech) {
            // A window ending in a pause waits for speech before recognition.
            const fresh = (frames.length - WINDOW + STRIDE) * FRAME;
            const window = frames.slice(-WINDOW);
            const audio = new Float32Array(FRAME * window.length);
            window.forEach((chunk, i) => audio.set(chunk, i * FRAME));
            if (!preview) frames = window.slice(STRIDE);
            const result = await speaker.run({
                audio: new ort.Tensor('float32', audio, [1, 1, audio.length])
            });
            current = tracker.match(result.embs.data, preview);
            if (!preview) saveReference(current, audio, fresh);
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
