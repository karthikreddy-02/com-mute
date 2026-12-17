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
        const state = await audio('start-recording', { streamId, tabId });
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
        case 'mute-voice':
        case 'filter-voice':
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
chrome.tabs.onUpdated.addListener((tabId, change) => {
    if (change.status === 'loading') stopTab(tabId);
});

// Brave exposes native messaging in the service worker. Relay one connection
// from this extension's offscreen audio page and close both ends together.
chrome.runtime.onConnect.addListener(port => {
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
