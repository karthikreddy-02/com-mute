// The offscreen document owns the session, even when this worker goes idle.
const offscreenUrl = chrome.runtime.getURL('offscreen.html');

async function hasDocument() {
    const contexts = await chrome.runtime.getContexts({
        contextTypes: ['OFFSCREEN_DOCUMENT'],
        documentUrls: [offscreenUrl]
    });
    return contexts.length > 0;
}

function audio(type, data) {
    return chrome.runtime.sendMessage({ target: 'offscreen', type, data });
}

async function status() {
    if (!await hasDocument()) return { running: false };
    return audio('status');
}

async function stop() {
    if (await hasDocument()) {
        try {
            await audio('stop-recording');
        } finally {
            // Closing also releases capture if the page stopped responding.
            await chrome.offscreen.closeDocument();
        }
    }
    return { running: false };
}

function shortsOrigin(url) {
    try {
        const page = new URL(url);
        if (page.protocol === 'https:' && /^(www\.|m\.)?youtube\.com$/.test(page.hostname) &&
            /^\/shorts\/[^/]+\/?$/.test(page.pathname)) return page.origin;
    } catch {}
    return null;
}

async function start(tabId) {
    const current = await status();
    if (current.running) return current;
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab || tab.id !== tabId || !/^https?:/.test(tab.url || '')) {
        throw new Error('Open the extension on a web page with a playing video.');
    }
    if (tab.mutedInfo?.muted) throw new Error('Unmute the tab first.');
    if (!await hasDocument()) {
        await chrome.offscreen.createDocument({
            url: 'offscreen.html',
            reasons: ['USER_MEDIA', 'WORKERS'],
            justification: 'Play the selected tab and recognize voices locally.'
        });
    }
    try {
        const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
        const state = await audio('start-recording', { streamId, tabId, shortsOrigin: shortsOrigin(tab.url) });
        if (!state?.running) throw new Error(state?.error || 'Audio did not start.');
        return state;
    } catch (error) {
        await stop().catch(() => {});
        throw error;
    }
}

// Serialize Start, Stop and navigation so an older cleanup cannot close a new session.
let pending = Promise.resolve();
function enqueue(task) {
    const result = pending.then(task);
    pending = result.catch(() => {});
    return result;
}

async function handle({ type, data }) {
    switch (type) {
        case 'start-capture': return start(data.tabId);
        case 'stop-capture': return stop();
        case 'status': return status();
        case 'ended': {
            const current = await status();
            if (!current.running) await stop();
            return current;
        }
        case 'toggle-mute':
        case 'set-lookahead':
        case 'set-strict':
        case 'set-wide':
        case 'set-voice-cc':
        case 'mute-voice':
        case 'reset-voices':
            return await hasDocument() ? audio(type, data) : { running: false };
        default: throw new Error('Unknown control.');
    }
}

chrome.runtime.onMessage.addListener((message, sender, respond) => {
    if (message.target !== 'controller') return;
    enqueue(() => handle(message)).then(respond, error => respond({ error: error.message }));
    return true;
});

function stopTab(tabId) {
    enqueue(async () => {
        const current = await status();
        if (current.tabId === tabId) await stop();
    });
}

chrome.tabs.onRemoved.addListener(stopTab);
chrome.tabs.onUpdated.addListener((tabId, change, tab) => {
    if (change.status !== 'loading' && !change.url) return;
    const next = shortsOrigin(change.url || tab.url);
    enqueue(async () => {
        const current = await status();
        if (current.tabId !== tabId) return;
        // A swipe can signal a new URL and a loading event while the same
        // tab stream continues. Do not carry voice profiles off the feed.
        if (current.shortsOrigin && current.shortsOrigin === next) {
            if (change.url) await audio('short-changed');
            return;
        }
        if (current.shortsOrigin || change.status === 'loading') await stop();
    });
});

// Brave exposes native messaging in the service worker. Relay one connection
// from this extension's offscreen audio page and close both ends together.
chrome.runtime.onConnect.addListener(port => {
    if (port.name === 'voice-cc' && port.sender?.url === offscreenUrl) {
        connectCaptions(port);
        return;
    }
    if (port.name === 'video-delay' && port.sender?.url === offscreenUrl) {
        connectVideo(port);
        return;
    }
    if (port.name !== 'voice-filter' || port.sender?.url !== offscreenUrl) {
        port.disconnect();
        return;
    }
    const host = chrome.runtime.connectNative('com.commute.filter');
    port.onMessage.addListener(message => host.postMessage(message));
    host.onMessage.addListener(message => port.postMessage(message));
    port.onDisconnect.addListener(() => host.disconnect());
    host.onDisconnect.addListener(() => {
        if (chrome.runtime.lastError) console.warn(chrome.runtime.lastError.message);
        port.disconnect();
    });
});

// Only the selected tab receives display text. Never relay tab audio here.
function connectCaptions(source) {
    let closed = false, player;
    source.onDisconnect.addListener(() => {
        closed = true;
        player?.disconnect();
    });
    source.onMessage.addListener(async message => {
        try {
            if (player) {
                player.postMessage({ text: message.text });
                return;
            }
            const tabId = message.tabId;
            await chrome.scripting.executeScript({ target: { tabId }, files: ['voice-cc.js'] });
            if (closed) return;
            player = chrome.tabs.connect(tabId, { name: 'voice-subtitles', frameId: 0 });
            player.onDisconnect.addListener(() => {
                void chrome.runtime.lastError;
                source.disconnect();
            });
            player.onMessage.addListener(() => {
                if (!closed) source.postMessage({ ready: true });
            });
        } catch {
            player?.disconnect();
            source.disconnect();
        }
    });
}

// This port carries timing and lifecycle events only. Video stays in the
// selected tab. A disconnected audio session must release the overlay too.
function connectVideo(audioPort) {
    let closed = false, player;
    audioPort.onDisconnect.addListener(() => {
        closed = true;
        player?.disconnect();
    });
    audioPort.onMessage.addListener(async message => {
        try {
            if (message.show && player) {
                player.postMessage({ show: true });
                return;
            }
            if (player || !Number.isInteger(message.tabId) || ![768, 1000].includes(message.delayMs)) {
                throw new Error('Invalid video delay request');
            }
            const tabId = message.tabId;
            await chrome.scripting.executeScript({ target: { tabId }, files: ['video-delay.js'] });
            if (closed) return;
            player = chrome.tabs.connect(tabId, { name: 'delay-player', frameId: 0 });
            player.onDisconnect.addListener(() => {
                void chrome.runtime.lastError;
                audioPort.disconnect();
            });
            player.onMessage.addListener(event => {
                if (!closed) audioPort.postMessage({ ready: event.ready === true });
            });
            player.postMessage({ delayMs: message.delayMs, shorts: message.shorts === true });
        } catch {
            player?.disconnect();
            audioPort.disconnect();
        }
    });
}
