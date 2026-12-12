// offscreen.js
// Step 1: playback plumbing — capture tab audio, delay it, gate it.
// Step 2: voice-activity detection — a parallel 16kHz analysis path runs
//         Silero VAD (ONNX) on the live stream and reports speaking/silent.

// How far behind live we play, in seconds. Keep as small as the decision
// latency allows to minimize audio/video desync.
const DELAY_SECONDS = 1.5;

// --- Playback graph (Step 1) ---
let media = null;
let audioCtx = null;
let sourceNode = null;
let delayNode = null;
let gateNode = null;
let muted = false;

// --- Analysis graph + VAD (Step 2) ---
let analysisCtx = null;
let analysisSource = null;
let vadNode = null;
let vadSilentGain = null;
let vadSession = null;
let vadState = null;     // Float32Array, shape [2,1,128] flattened
let vadQueue = [];
let vadRunning = false;
let speaking = false;
let redemption = 0;

const VAD_THRESHOLD = 0.5;       // prob >= this -> speech
const REDEMPTION_FRAMES = 8;     // ~256ms hangover so the indicator doesn't flicker
const MAX_QUEUE = 50;            // drop oldest frames if inference falls behind

chrome.runtime.onMessage.addListener((message) => {
    if (message.target !== 'offscreen') return;

    switch (message.type) {
        case 'start-recording':
            start(message.data);
            break;
        case 'stop-recording':
            stop();
            break;
        case 'toggle-mute':
            setMuted(Boolean(message.data));
            break;
        default:
            break;
    }
});

async function start(streamId) {
    if (media) return; // already running

    try {
        media = await navigator.mediaDevices.getUserMedia({
            audio: {
                mandatory: {
                    chromeMediaSource: 'tab',
                    chromeMediaSourceId: streamId
                }
            },
            video: false
        });
    } catch (err) {
        console.error('getUserMedia (tab) failed:', err);
        media = null;
        return;
    }

    startPlayback();
    startAnalysis().catch((err) => console.error('VAD analysis failed to start:', err));
}

// ---------------------------------------------------------------------------
// Playback: source -> delay -> gate -> speakers
// ---------------------------------------------------------------------------
function startPlayback() {
    audioCtx = new AudioContext();
    sourceNode = audioCtx.createMediaStreamSource(media);

    delayNode = audioCtx.createDelay(10);
    delayNode.delayTime.value = DELAY_SECONDS;

    gateNode = audioCtx.createGain();
    gateNode.gain.value = muted ? 0 : 1;

    sourceNode.connect(delayNode);
    delayNode.connect(gateNode);
    gateNode.connect(audioCtx.destination);

    console.log(`Playback started. Delay=${DELAY_SECONDS}s, muted=${muted}`);
}

function setMuted(value) {
    muted = value;
    if (gateNode && audioCtx) {
        const now = audioCtx.currentTime;
        gateNode.gain.setTargetAtTime(muted ? 0 : 1, now, 0.02);
    }
    console.log('Muted:', muted);
}

// ---------------------------------------------------------------------------
// Analysis: a separate 16kHz context feeds Silero VAD.
// Kept off the playback context so playback stays full quality.
// ---------------------------------------------------------------------------
async function initVadSession() {
    if (vadSession) return;
    ort.env.wasm.wasmPaths = chrome.runtime.getURL('vendor/');
    ort.env.wasm.numThreads = 1;
    vadSession = await ort.InferenceSession.create(
        chrome.runtime.getURL('models/silero_vad.onnx'),
        { executionProviders: ['wasm'] }
    );
    console.log('Silero VAD session ready.');
}

function resetVadState() {
    vadState = new Float32Array(2 * 1 * 128);
    vadQueue = [];
    speaking = false;
    redemption = 0;
}

async function startAnalysis() {
    await initVadSession();
    resetVadState();

    analysisCtx = new AudioContext({ sampleRate: 16000 });
    analysisSource = analysisCtx.createMediaStreamSource(media);

    await analysisCtx.audioWorklet.addModule(chrome.runtime.getURL('vad-processor.js'));
    vadNode = new AudioWorkletNode(analysisCtx, 'vad-frame-processor');

    // The worklet must reach a destination to be pulled, but we don't want to
    // hear it — route through a silent gain so it runs without audio output.
    vadSilentGain = analysisCtx.createGain();
    vadSilentGain.gain.value = 0;

    analysisSource.connect(vadNode);
    vadNode.connect(vadSilentGain);
    vadSilentGain.connect(analysisCtx.destination);

    vadNode.port.onmessage = (event) => {
        vadQueue.push(event.data);
        if (vadQueue.length > MAX_QUEUE) vadQueue.shift();
        pumpVad();
    };
}

async function pumpVad() {
    if (vadRunning || !vadSession) return;
    vadRunning = true;
    try {
        while (vadQueue.length > 0) {
            const frame = vadQueue.shift();
            await runVadFrame(frame);
        }
    } finally {
        vadRunning = false;
    }
}

async function runVadFrame(frame) {
    try {
        const feeds = {
            input: new ort.Tensor('float32', frame, [1, frame.length]),
            state: new ort.Tensor('float32', vadState, [2, 1, 128]),
            sr: new ort.Tensor('int64', BigInt64Array.from([16000n]), [])
        };
        const out = await vadSession.run(feeds);
        vadState = out.stateN.data; // feed state forward
        updateSpeaking(out.output.data[0]);
    } catch (err) {
        console.error('VAD inference error:', err);
    }
}

function updateSpeaking(prob) {
    const was = speaking;
    if (prob >= VAD_THRESHOLD) {
        speaking = true;
        redemption = REDEMPTION_FRAMES;
    } else if (speaking) {
        if (--redemption <= 0) speaking = false;
    }
    if (speaking !== was) {
        // popup may be closed; ignore "no receiver" errors.
        chrome.runtime.sendMessage({ type: 'vad-status', data: { speaking } }).catch(() => {});
    }
}

// ---------------------------------------------------------------------------
function stop() {
    // playback
    if (media) {
        media.getTracks().forEach((track) => track.stop());
        media = null;
    }
    if (audioCtx) {
        audioCtx.close();
        audioCtx = null;
    }
    sourceNode = null;
    delayNode = null;
    gateNode = null;

    // analysis
    if (vadNode) {
        vadNode.port.onmessage = null;
    }
    if (analysisCtx) {
        analysisCtx.close();
        analysisCtx = null;
    }
    analysisSource = null;
    vadNode = null;
    vadSilentGain = null;
    vadQueue = [];

    console.log('Stopped.');
}
