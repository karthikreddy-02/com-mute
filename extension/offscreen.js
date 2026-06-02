// offscreen.js
// Step 1: Browser audio plumbing for live muting.
// Capture tab audio -> DelayNode (broadcast buffer) -> GainNode (the "gate")
// -> speakers. The delay gives us headroom to decide who is speaking before
// the audio reaches the user. For now the gate is driven by a manual toggle;
// later steps will drive it from speaker detection.

// How far behind live we play, in seconds. Keep as small as the decision
// latency allows to minimize audio/video desync.
const DELAY_SECONDS = 1.5;

let media = null;
let audioCtx = null;
let sourceNode = null;
let delayNode = null;
let gateNode = null;
let muted = false;

chrome.runtime.onMessage.addListener((message) => {
    if (message.target !== 'offscreen') return;

    switch (message.type) {
        case 'start-recording':
            startPlayback(message.data);
            break;
        case 'stop-recording':
            stopPlayback();
            break;
        case 'toggle-mute':
            setMuted(Boolean(message.data));
            break;
        default:
            break;
    }
});

async function startPlayback(streamId) {
    if (media) {
        // already running
        return;
    }

    try {
        // Audio-only capture of the target tab.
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

    // Build the Web Audio graph:
    //   source -> delay -> gate -> destination
    audioCtx = new AudioContext();
    sourceNode = audioCtx.createMediaStreamSource(media);

    delayNode = audioCtx.createDelay(10); // max 10s buffer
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
        // Smooth ramp (~20ms) so toggling doesn't produce an audible click/pop.
        const now = audioCtx.currentTime;
        gateNode.gain.setTargetAtTime(muted ? 0 : 1, now, 0.02);
    }
    console.log('Muted:', muted);
}

function stopPlayback() {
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
    console.log('Playback stopped.');
}
