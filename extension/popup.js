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
    if (s.muteId) {
        const voice = 'Voice ' + s.muteId;
        if (s.filtering) return voice + (s.lookaheadMs ? ' mute is on with lookahead.' : ' mute is on.');
        if (s.filterError) return voice + ' mute is using backup matching.';
        return 'Muting ' + voice + '…';
    }
    if (s.current) return 'Voice ' + s.current + ' is speaking.';
    return s.speaking ? 'Listening for a clear voice…' : 'Waiting for speech…';
}

function render(s) {
    state = s;
    const local = s.running && s.tabId === activeTab;
    element('badge').textContent = s.running ? 'Listening' : 'Idle';
    element('badge').classList.toggle('live', s.running);
    startButton.hidden = s.running;
    stopButton.hidden = !s.running;
    muteButton.hidden = !local;
    element('options').hidden = !local;
    element('strict').checked = !!s.strict;
    element('wide').checked = !!s.wide;
    element('voice-cc').checked = !!s.voiceCC;
    element('strict').disabled = element('wide').disabled = element('voice-cc').disabled = busy;
    element('lookahead').value = String(s.lookaheadMs || 0);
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
            button.className = 'voice-mute';
            row.append('Voice ' + id, button);
            list.append(row);
        }
        row.classList.toggle('active', s.current === id);
        row.classList.toggle('selected', muted);
        const button = row.lastChild;
        button.textContent = muted ? 'Unmute' : 'Mute';
        button.setAttribute('aria-label', button.textContent + ' voice ' + id);
        button.setAttribute('aria-pressed', String(muted));
        button.disabled = busy || (!!s.muteId && !muted);
    });
    element('limit').textContent = s.muteId
        ? 'Unmute Voice ' + s.muteId + ' to choose another voice. Some words can still come through.'
        : 'Mute one voice until you unmute it or stop listening. Some words can still come through.';
    const warning = s.filterError || s.optionError;
    element('warning').textContent = local && warning || '';
    element('warning').hidden = !local || !warning;
    for (const button of document.querySelectorAll('button:not(#captions):not(.voice-mute)')) button.disabled = busy;
    element('reset').disabled = busy || !!s.muteId;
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
element('lookahead').onchange = event => control('set-lookahead', Number(event.target.value));
element('strict').onchange = event => control('set-strict', event.target.checked);
element('wide').onchange = event => control('set-wide', event.target.checked);
element('voice-cc').onchange = event => control('set-voice-cc', event.target.checked);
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
