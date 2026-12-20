let session = null;

function state() {
    if (!session) return { running: false };
    const { tabId, muted, analysis, speaking, current, voices, muteId, shortsOrigin } = session;
    return { running: true, tabId, muted, analysis, speaking, current,
        muteId, shortsOrigin,
        lookaheadMs: session.lookaheadMs || 0,
        strict: !!session.strict, wide: !!session.wide, voiceCC: !!session.voiceCC,
        optionError: session.filter?.ccError ||
            (session.wide && session.filter?.active && !session.filter.wide
                ? 'Update the Mac helper to use the wider filter.' : null) ||
            (session.strict && session.filter?.active && !session.filter.supportsStrict
                ? 'Update the Mac helper to use strict mute.' : null),
        filterId: session.filter?.id || null, filtering: !!session.filter?.active,
        filterError: session.filterError || null,
        voices: voices.map(id => ({ id, muted: muteId === id })) };
}

function notify(error) {
    chrome.runtime.sendMessage({ target: 'popup', state: state(), error }).catch(() => {});
}

function applyVolume(s) {
    const now = s.output.currentTime;
    const gain = s.volume.gain;
    // While the separator starts or recovers, cover recognized speech with
    // the browser matcher. Never forget the selection during pauses.
    const block = !s.filter?.active && s.muteId != null && s.current === s.muteId;
    gain.cancelScheduledValues(now);
    gain.setTargetAtTime(s.muted || block ? 0 : 1, now, 0.008);
    // Release only the temporary volume change if the worker stalls.
    if (block && !s.muted) gain.setTargetAtTime(1, now + 0.85, 0.008);
}

function stopAnalysis(s) {
    clearTimeout(s.retry);
    s.muteId = null;
    stopFilter(s);
    s.worker?.terminate();
    s.worker = null;
    if (s.frames) s.frames.port.onmessage = null;
    s.input?.close().catch(() => {});
    s.input = null;
    s.frames = null;
    s.current = null;
    s.speaking = false;
    s.voices = [];
}

async function stop(error) {
    if (!session) return;
    const s = session;
    session = null;
    clearInterval(s.checkAudio);
    clearTimeout(s.modelTimeout);
    stopAnalysis(s);
    s.media?.getTracks().forEach(track => track.stop());
    await s.output.close().catch(() => {});
    notify(error);
}

async function ended(s, error) {
    if (s !== session) return;
    await stop(error);
    chrome.runtime.sendMessage({ target: 'controller', type: 'ended' }).catch(() => {});
}

// A live track can still supply only zeroes. Check before the volume control
// so a deliberate mute never looks like a failed capture. Remove this tap
// after the first signal, allowing normal pauses and silence from then on.
function checkStartupAudio(s, source) {
    const meter = s.output.createAnalyser();
    source.connect(meter);
    const samples = new Float32Array(meter.fftSize);
    const deadline = performance.now() + 6000;
    s.checkAudio = setInterval(() => {
        meter.getFloatTimeDomainData(samples);
        if (samples.some(value => Math.abs(value) > 0.00001)) {
            clearInterval(s.checkAudio);
            source.disconnect(meter);
        } else if (performance.now() >= deadline) {
            ended(s, 'No audio arrived. Capture stopped. Play the video with sound and retry.');
        }
    }, 80);
}

async function withTimeout(promise, message) {
    let timer;
    try {
        return await Promise.race([promise, new Promise((_, reject) => {
            timer = setTimeout(() => reject(new Error(message)), 4000);
        })]);
    } finally {
        clearTimeout(timer);
    }
}

async function start({ streamId, tabId, shortsOrigin }) {
    if (session) return state();
    const s = session = {
        tabId, output: new AudioContext({ latencyHint: 'interactive', sampleRate: 48000 }),
        muted: false, muteId: null, shortsOrigin, voices: [], current: null,
        speaking: false, analysis: 'loading'
    };
    try {
        // Make sure playback is available before taking over the tab's audio.
        await withTimeout(s.output.resume(), 'Playback is blocked. Play the video and retry.');
        if (s.output.state !== 'running') throw new Error('Playback is unavailable.');
        const request = navigator.mediaDevices.getUserMedia({
            audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } },
            video: false
        });
        request.then(stream => {
            if (session !== s) stream.getTracks().forEach(track => track.stop());
        }, () => {});
        s.media = await withTimeout(request, 'The tab did not provide audio.');
        const [track] = s.media.getAudioTracks();
        if (session !== s || track?.readyState !== 'live') throw new Error('No live audio track.');
        s.volume = s.output.createGain();
        const source = s.source = s.output.createMediaStreamSource(s.media);
        s.dry = s.output.createGain();
        source.connect(s.dry).connect(s.volume).connect(s.output.destination);
        checkStartupAudio(s, source);
        track.onended = () => ended(s);
        s.media.oninactive = () => ended(s);
        s.output.onstatechange = () => {
            if (s.output.state !== 'running') ended(s, 'Audio output stopped. Capture ended.');
        };
        if (s.output.state !== 'running') throw new Error('Playback stopped during setup.');
        startAnalysis(s).catch(error => analysisFailed(s, error));
        return state();
    } catch (error) {
        if (session === s) await stop();
        throw error;
    }
}

function analysisFailed(s, error) {
    if (session !== s) return;
    clearTimeout(s.modelTimeout);
    console.warn('Recognition stopped:', error);
    stopAnalysis(s);
    s.analysis = 'failed';
    applyVolume(s);
    notify();
}

async function startAnalysis(s) {
    const worker = s.worker = new Worker('recognition.js');
    s.modelTimeout = setTimeout(() => analysisFailed(s, 'Model loading timed out'), 15000);
    // Limit in-flight audio to about 250 ms. Ignore old results after a gap.
    let pending = 0;
    let generation = 0;
    let dropped = false;
    // The helper checks the selected voice itself. Suspend discovery during
    // filtering to avoid enrolling combinations of overlapping speakers.
    s.pauseMatching = () => {
        generation++;
        dropped = true;
        s.current = null;
        s.speaking = false;
    };
    s.reset = () => {
        generation++;
        worker.postMessage({ type: 'reset' });
        s.current = null;
        s.speaking = false;
        s.voices = [];
    };
    const fail = error => analysisFailed(s, error);
    worker.onerror = fail;
    worker.onmessageerror = fail;
    worker.onmessage = ({ data }) => {
        if (worker !== s.worker) return;
        if (data.error) return fail(data.error);
        if ('reference' in data) {
            if (!s.filter || s.filter.id !== data.id) return;
            if (!data.reference) return filterFailed(s, s.filter, 'Wait for more speech and retry.');
            try {
                s.filter.port.postMessage({ type: 'enroll', pcm: encodePcm(data.reference), wide: !!s.wide,
                    lookahead: !!s.filter.lookaheadMs, lookaheadMs: s.filter.lookaheadMs });
            } catch {
                filterFailed(s, s.filter, 'Helper disconnected.');
            }
            return;
        }
        if (data.ready) {
            clearTimeout(s.modelTimeout);
            s.analysis = 'ready';
            notify();
            return;
        }
        pending--;
        if (data.generation !== generation) return;
        const changed = s.speaking !== data.speaking || s.current !== data.current ||
            s.voices.length !== data.count;
        s.speaking = data.speaking;
        s.current = data.current;
        if (s.voices.length !== data.count) {
            s.voices = Array.from({ length: data.count }, (_, i) => i + 1);
        }
        if (changed || data.matched) applyVolume(s);
        if (changed) notify();
    };

    // Keep the 16 kHz mono analysis path separate from full quality output.
    const input = s.input = new AudioContext({ sampleRate: 16000 });
    await withTimeout(input.resume(), 'Analysis audio is unavailable.');
    await input.audioWorklet.addModule('vad-processor.js');
    if (s.worker !== worker) return;
    const frames = s.frames = new AudioWorkletNode(input, 'vad-frame-processor', {
        channelCount: 1, channelCountMode: 'explicit'
    });
    frames.onprocessorerror = fail;
    input.createMediaStreamSource(s.media).connect(frames);
    const silent = input.createGain();
    silent.gain.value = 0;
    frames.connect(silent).connect(input.destination);
    frames.port.onmessage = ({ data }) => {
        if (s.analysis !== 'ready' || s.worker !== worker || s.filter?.active) return;
        if (pending >= 8) {
            if (!dropped) {
                dropped = true;
                generation++;
                s.current = null;
                applyVolume(s);
                notify();
            }
            return;
        }
        pending++;
        worker.postMessage({ frame: data, generation, dropped }, [data.buffer]);
        dropped = false;
    };
}

async function command({ type, data }) {
    if (type === 'start-recording') return start(data);
    if (type === 'stop-recording') await stop();
    if (!session || type === 'status') return state();
    const s = session;
    if (type === 'short-changed') {
        if (s.filter) {
            s.filter.newClip = true;
            refreshPicture(s, s.filter);
            if (s.voiceCC) configureCaptions(s, s.filter);
        }
        s.pauseMatching?.();
    }
    if (type === 'set-strict') {
        s.strict = Boolean(data);
        s.filter?.node?.port.postMessage({ strict: s.strict });
    }
    if (type === 'set-wide' && !!s.wide !== Boolean(data)) {
        // Conversion changes the sample delay. Start a new helper and mixer
        // for the same voice so queued estimates keep their own clock.
        s.wide = Boolean(data);
        if (s.muteId) selectVoice(s, s.muteId);
    }
    if (type === 'set-voice-cc') {
        s.voiceCC = Boolean(data);
        if (s.filter) configureCaptions(s, s.filter);
    }
    if (type === 'toggle-mute') s.muted = Boolean(data);
    if (type === 'set-lookahead' && (s.lookaheadMs || 0) !== data) {
        if (![0, 768, 1000].includes(data)) throw new Error('Unsupported playback delay.');
        s.lookaheadMs = data;
        if (s.muteId) selectVoice(s, s.muteId);
    }
    if (type === 'mute-voice' && s.worker && s.voices.includes(data.id)) {
        if (data.muted && s.muteId && data.id !== s.muteId) {
            throw new Error('Unmute Voice ' + s.muteId + ' before choosing another voice.');
        }
        if (data.muted || s.muteId === data.id) selectVoice(s, data.muted ? data.id : null);
    }
    if (type === 'reset-voices' && s.worker) {
        selectVoice(s, null);
        s.reset();
    }
    applyVolume(s);
    notify();
    return state();
}

chrome.runtime.onMessage.addListener((message, sender, respond) => {
    if (message.target !== 'offscreen') return;
    command(message).then(respond, error => respond({ error: error.message }));
    return true;
});
