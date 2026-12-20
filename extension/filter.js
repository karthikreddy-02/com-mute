// The service worker relays this private port to the native helper. Raw audio never enters
// the popup, a content script, extension storage or a network connection.
function encodePcm(samples) {
    const bytes = new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength);
    let result = '';
    for (let i = 0; i < bytes.length; i += 8192) {
        result += String.fromCharCode(...bytes.subarray(i, i + 8192));
    }
    return btoa(result);
}

function decodePcm(encoded) {
    const raw = atob(encoded);
    if (raw.length !== 1920 * 4) throw new Error('Invalid estimate size');
    const bytes = Uint8Array.from(raw, c => c.charCodeAt(0));
    const samples = new Float32Array(bytes.buffer);
    if (!samples.every(Number.isFinite)) throw new Error('Invalid estimate');
    return samples;
}

// A missing estimate leaves the original sound in the mixer. Keep filtering
// after a transient CPU spike. Stop only for sustained losses or a hung host.
function overloaded(f, seq) {
    f.late++;
    f.recentMisses = f.recentMisses.filter(previous => seq - previous < 50);
    f.recentMisses.push(seq);
    return f.recentMisses.length >= 15; // 30% of a two-second window
}

function blend(s, wet, enable) {
    const now = s.output.currentTime;
    for (const [gain, value] of [[s.dry.gain, enable ? 0 : 1], [wet.gain, enable ? 1 : 0]]) {
        gain.cancelScheduledValues(now);
        gain.setValueAtTime(gain.value, now);
        gain.linearRampToValueAtTime(value, now + 0.012);
    }
}

function closeCaptions(f) {
    const port = f.captions;
    f.captions = null;
    f.ccReady = false;
    f.epoch++;
    port?.disconnect();
}

function configureCaptions(s, f) {
    closeCaptions(f);
    f.ccError = null;
    if (!s.voiceCC || !f.active) return;
    if (!f.supportsCC) {
        f.ccError = 'Install the English caption model and update the Mac helper.';
        return;
    }
    const unavailable = () => {
        if (s.filter !== f) return;
        closeCaptions(f);
        f.ccError = 'Cannot show captions on this page.';
        notify();
    };
    try {
        const port = f.captions = chrome.runtime.connect({ name: 'voice-cc' });
        port.onDisconnect.addListener(() => {
            void chrome.runtime.lastError;
            if (f.captions === port) unavailable();
        });
        port.onMessage.addListener(({ ready }) => {
            if (f.captions === port) f.ccReady = !!ready;
        });
        port.postMessage({ tabId: s.tabId });
    } catch {
        unavailable();
    }
}

function showCaption(f, message) {
    if (!f.ccReady || message.cc !== f.epoch) return;
    if (message.ccError) {
        closeCaptions(f);
        f.supportsCC = false;
        f.ccError = 'Local captions stopped. Check whisper-cli and the English model.';
        notify();
    } else if (message.caption) {
        try {
            f.captions.postMessage({ text: 'Voice ' + f.id + ' · ' + message.caption });
        } catch {
            closeCaptions(f);
            f.ccError = 'Cannot show captions on this page.';
            notify();
        }
    }
}

function stopFilter(s) {
    const f = s.filter;
    if (!f) return;
    s.filter = null;
    clearTimeout(f.timeout);
    clearTimeout(f.pictureTimer);
    closeCaptions(f);
    f.port?.disconnect();
    f.picture?.disconnect();
    if (f.node) {
        f.node.port.onmessage = null;
        blend(s, f.wet, false);
        setTimeout(() => {
            f.node.port.postMessage({ stop: true });
            if (s.output.state !== 'closed') s.source.disconnect(f.node);
            f.node.disconnect();
            f.wet.disconnect();
            f.node.port.close();
        }, 30);
    }
}

function selectVoice(s, id) {
    clearTimeout(s.retry);
    s.muteId = id;
    s.retries = 0;
    s.filterError = null;
    startFilter(s, id);
}

function filterFailed(s, f, message) {
    if (s.filter !== f) return;
    stopFilter(s);
    if (s.muteId !== f.id) return;
    // Keep the user's request separate from the life of a helper process.
    // A removed Shorts player cannot keep displaying delayed video.
    if (f.lookaheadMs) {
        s.lookaheadMs = 0;
        s.filterError = 'Lookahead stopped. Switching to regular voice mute.';
        startFilter(s, f.id);
    } else {
        s.filterError = message + ' The tab goes quiet when this voice matches.';
        if (s.retries < 2) {
            const wait = [1000, 4000][s.retries++];
            s.retry = setTimeout(() => {
                if (s.muteId === f.id && !s.filter) startFilter(s, f.id);
            }, wait);
        }
    }
    applyVolume(s);
    notify();
}

// Shorts may replace or empty the old video before reporting the URL change.
// Keep the audio queue and speaker sample while the next player starts.
function refreshPicture(s, f, attempt = 0) {
    if (s.filter !== f || !f.active || !f.lookaheadMs) return;
    const previous = f.picture;
    f.picture = null;
    f.pictureReady = false;
    previous?.disconnect();
    clearTimeout(f.pictureTimer);
    f.pictureTimer = setTimeout(() => {
        if (s.filter === f) startPicture(s, f, attempt + 1);
    }, attempt ? 500 : 250);
}

function startPicture(s, f, attempt = 0) {
    const picture = f.picture = chrome.runtime.connect({ name: 'video-delay' });
    const failed = () => {
        if (s.filter !== f || f.picture !== picture) return;
        if (s.shortsOrigin && f.active && attempt < 4) refreshPicture(s, f, attempt);
        else filterFailed(s, f, 'Lookahead needs a visible video.');
    };
    if (attempt) f.pictureTimer = setTimeout(failed, 2500);
    picture.onDisconnect.addListener(() => {
        void chrome.runtime.lastError;
        failed();
    });
    picture.onMessage.addListener(message => {
        if (s.filter !== f || f.picture !== picture) return;
        if (!message.ready) return failed();
        clearTimeout(f.pictureTimer);
        f.pictureReady = true;
        if (f.active) picture.postMessage({ show: true });
    });
    picture.postMessage({ tabId: s.tabId, delayMs: f.delay / 48, shorts: !!s.shortsOrigin });
}

async function routeFilter(s, f, message) {
    f.supportsCC = !!message.voiceCC;
    f.supportsStrict = !!message.strict;
    f.wide = !!message.wide;
    const lag = message.lag;
    const extra = f.delayBlocks * 1920;
    if (!!message.lookahead !== !!f.lookaheadMs || !Number.isInteger(lag) ||
        lag < extra || lag > extra + 1920) throw new Error('Incompatible helper timing');
    if (!s.filterModule) {
        s.filterModule = s.output.audioWorklet.addModule('filter-processor.js');
    }
    await s.filterModule;
    if (s.filter !== f) return;
    if (f.lookaheadMs) startPicture(s, f);
    const node = f.node = new AudioWorkletNode(s.output, 'voice-filter', {
        outputChannelCount: [2], processorOptions: { lag, delay: f.delay, strict: !!s.strict }
    });
    f.wet = s.output.createGain();
    f.wet.gain.value = 0;
    node.onprocessorerror = () => filterFailed(s, f, 'Voice separation stopped.');
    node.port.onmessage = ({ data }) => {
        if (s.filter !== f) return;
        if (data.late) {
            if (overloaded(f, data.seq)) {
                filterFailed(s, f, 'Processing fell behind.');
            }
            return;
        }
        if (data.seq - f.received >= 8) {
            filterFailed(s, f, 'The helper timed out.');
            return;
        }
        try {
            if (!f.active && f.pictureReady && (data.seq + 1) * 1920 >= f.delay &&
                f.received >= f.delayBlocks + 2) {
                f.picture?.postMessage({ show: true });
                f.active = true;
                configureCaptions(s, f);
                s.filterError = null;
                s.pauseMatching();
                applyVolume(s);
                clearTimeout(f.timeout);
                blend(s, f.wet, true);
                notify();
            }
            f.port.postMessage({ type: 'audio', seq: data.seq, pcm: encodePcm(data.samples),
                newClip: !!f.newClip, cc: f.ccReady ? f.epoch : 0 });
            f.newClip = false;
        } catch {
            filterFailed(s, f, 'Helper disconnected.');
        }
    };
    s.source.connect(node).connect(f.wet).connect(s.volume);
}

function startFilter(s, id) {
    stopFilter(s);
    if (!id) return;
    const lookaheadMs = s.lookaheadMs || 0;
    // The helper queues 40 ms blocks. The rest of the playback delay
    // covers capture, processing and messaging (128 or 160 ms).
    const delayBlocks = lookaheadMs === 1000 ? 21 : lookaheadMs === 768 ? 16 : 0;
    const f = s.filter = {
        id, active: false, received: 0, late: 0, recentMisses: [], epoch: 0,
        lookaheadMs, delayBlocks, pictureReady: !lookaheadMs, delay: (lookaheadMs || 128) * 48
    };
    const fail = () => filterFailed(s, f, 'Check the Mac helper.');
    f.timeout = setTimeout(fail, 12000);
    try {
        const port = f.port = chrome.runtime.connect({ name: 'voice-filter' });
        port.onDisconnect.addListener(() => {
            if (chrome.runtime.lastError) console.warn(chrome.runtime.lastError.message);
            fail();
        });
        port.onMessage.addListener(message => {
            if (s.filter !== f) return;
            try {
                if (message.type === 'connected') {
                    s.worker.postMessage({ type: 'reference', id });
                } else if (message.type === 'ready') {
                    routeFilter(s, f, message).catch(fail);
                } else if (message.type === 'estimate' && message.seq === f.received) {
                    const samples = decodePcm(message.pcm);
                    f.node.port.postMessage({ samples, seq: f.received++, detected: !!message.detected,
                        shortRelease: !!message.shortRelease }, [samples.buffer]);
                    if (message.cc) showCaption(f, message);
                } else {
                    fail();
                }
            } catch {
                fail();
            }
        });
    } catch {
        fail();
    }
}
