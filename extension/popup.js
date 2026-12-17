const element = id => document.getElementById(id);
const startButton = element('start-btn');
const stopButton = element('stop-btn');
const muteButton = element('mute-btn');
const list = element('voices');
let activeTab;
let state = { running: false };
let busy = false;

function describe(s) {
    if (!s.running) return 'Play a video, then start listening. Voices appear as people speak.';
    if (s.tabId !== activeTab) return 'Listening in another tab. Stop before switching tabs.';
    if (s.analysis === 'failed') return 'Voice matching failed. Check the local model and restart listening.';
    if (s.analysis === 'loading') return 'Loading local voice matching…';
    if (s.muted) return 'All tab audio is muted.';
    if (s.filterId) {
        if (s.filtering && s.lookahead) return 'Filtering Voice ' + s.filterId + ' with lookahead.';
        return s.filtering ? 'Filtering Voice ' + s.filterId + '. Restore to find new voices.'
            : 'Starting filter for Voice ' + s.filterId + '…';
    }
    if (s.current) return 'Voice ' + s.current + ' is speaking.';
    return s.speaking ? 'Listening for a clear voice…' : 'Waiting for speech…';
}

function render(s) {
    state = s;
    const local = s.running && s.tabId === activeTab;
    if (local && s.filterError && !busy) {
        element('error').textContent = s.filterError;
        element('error').hidden = false;
    }
    element('badge').textContent = s.running ? 'Listening' : 'Idle';
    element('badge').classList.toggle('live', s.running);
    startButton.hidden = s.running;
    stopButton.hidden = !s.running;
    muteButton.hidden = !local;
    element('delay-row').hidden = !local;
    element('lookahead').checked = !!s.lookahead;
    element('lookahead').disabled = busy;
    muteButton.textContent = s.muted ? 'Unmute all' : 'Mute all';
    muteButton.setAttribute('aria-pressed', String(!!s.muted));
    element('status').textContent = describe(s);
    const voices = local ? s.voices : [];
    element('reset').hidden = !voices.length;
    while (list.children.length > voices.length) list.lastChild.remove();
    voices.forEach(({ id, muted }, i) => {
        let row = list.children[i];
        if (!row) {
            row = document.createElement('li');
            const button = document.createElement('button');
            button.onclick = () => control('mute-voice', {
                id, muted: button.getAttribute('aria-pressed') !== 'true'
            });
            const filter = document.createElement('button');
            filter.className = 'filter';
            filter.onclick = () => control('filter-voice', { id: state.filterId === id ? null : id });
            button.className = 'turn';
            row.append('Voice ' + id, filter, button);
            list.append(row);
        }
        row.classList.toggle('active', s.current === id);
        const filter = row.querySelector('.filter');
        const selected = s.filterId === id;
        filter.textContent = selected ? 'Restore' : 'Filter';
        filter.setAttribute('aria-pressed', String(selected));
        filter.setAttribute('aria-label', filter.textContent + ' voice ' + id);
        const button = row.lastChild;
        button.textContent = muted ? 'Unmute' : 'Mute turn';
        button.setAttribute('aria-label', button.textContent + ' voice ' + id);
        button.setAttribute('aria-pressed', String(muted));
    });
    for (const button of document.querySelectorAll('button:not(#captions)')) button.disabled = busy;
}

async function control(type, data) {
    if (busy) return;
    busy = true;
    element('error').hidden = true;
    render(state);
    if (type === 'start-capture') element('status').textContent = 'Connecting to this tab…';
    try {
        const result = await chrome.runtime.sendMessage({ target: 'controller', type, data });
        if (!result || result.error) throw new Error(result?.error || 'No response from the extension.');
        state = result;
    } catch (error) {
        element('error').textContent = error.message;
        element('error').hidden = false;
    } finally {
        busy = false;
        render(state);
    }
}

startButton.onclick = () => control('start-capture', { tabId: activeTab });
stopButton.onclick = () => control('stop-capture');
muteButton.onclick = () => control('toggle-mute', !state.muted);
element('reset').onclick = () => control('reset-voices');
element('lookahead').onchange = event => control('set-lookahead', event.target.checked);
element('captions').onclick = async () => {
    const label = element('caption-result');
    try {
        const [response] = await chrome.scripting.executeScript({
            target: { tabId: activeTab }, func: togglePlayerCaptions
        });
        label.textContent = response.result || 'Use the player caption controls.';
    } catch {
        label.textContent = 'Cannot control captions here. Use the player menu.';
    }
    label.hidden = false;
};

chrome.runtime.onMessage.addListener(message => {
    if (message.target !== 'popup') return;
    if (message.error) {
        element('error').textContent = message.error;
        element('error').hidden = false;
    }
    render(message.state);
});

chrome.tabs.query({ active: true, currentWindow: true }).then(([tab]) => {
    activeTab = tab?.id;
    control('status');
});
